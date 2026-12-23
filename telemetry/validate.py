"""Validation gate: schema, keys, ranges, duplicates, missingness, leakage."""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import roc_auc_score

SCHEMA = {
    "ts": "datetime", "cell_id": "string", "latency_ms": (0, 2000),
    "packet_loss_pct": (0, 100), "throughput_mbps": (0, 5000),
    "call_drop_rate_pct": (0, 100), "active_users": (0, 100_000),
    "signal_dbm": (-140, -30), "is_incident": (0, 1),
}
RANGES = {k: v for k, v in SCHEMA.items() if isinstance(v, tuple)}

# Known only after an incident is confirmed, so never allowed as model inputs.
LABEL_COLUMNS = {"is_incident", "incident_id", "kind", "start", "end", "duration_h", "peak_severity"}


class SchemaError(ValueError):
    pass


def check_schema(df: pd.DataFrame) -> None:
    missing = set(SCHEMA) - set(df.columns)
    if missing:
        raise SchemaError(f"missing columns: {sorted(missing)}")
    if not pd.api.types.is_datetime64_any_dtype(df["ts"]):
        raise SchemaError("ts must be a datetime column")
    bad = [c for c in RANGES if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise SchemaError(f"non-numeric KPI columns: {bad}")


def split_rejects(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (accepted, rejects). Each reject has one reason; no row is lost."""
    check_schema(raw)
    reason = pd.Series(pd.NA, index=raw.index, dtype="string")

    def flag(mask, name):
        reason[mask & reason.isna()] = name

    flag(raw["cell_id"].isna() | raw["ts"].isna(), "null_key")
    out = pd.Series(False, index=raw.index)
    for col, (lo, hi) in RANGES.items():
        out |= raw[col].notna() & ~raw[col].between(lo, hi)
    flag(out, "out_of_range")
    flag(raw[list(RANGES)].isna().any(axis=1), "missing_kpi")
    ok = reason.isna()
    dup = raw[ok].duplicated(["cell_id", "ts"], keep="first")
    flag(dup.reindex(raw.index, fill_value=False), "duplicate_key")

    rejects = raw[reason.notna()].assign(reject_reason=reason[reason.notna()])
    accepted = raw[reason.isna()].sort_values(["cell_id", "ts"]).reset_index(drop=True)
    return accepted, rejects


def leakage_report(X: pd.DataFrame, y: pd.Series, limit: float = 0.98) -> pd.Series:
    """Single-feature AUC. A lone feature that nearly solves the task is suspect."""
    banned = LABEL_COLUMNS & set(X.columns)
    if banned:
        raise ValueError(f"label-derived columns used as features: {sorted(banned)}")
    auc = X.apply(lambda s: roc_auc_score(y, s.fillna(s.median())))
    auc = auc.where(auc >= 0.5, 1 - auc).sort_values(ascending=False)
    if auc.iloc[0] >= limit:
        raise ValueError(f"possible leakage: {auc.index[0]} alone has AUC {auc.iloc[0]:.3f}")
    return auc

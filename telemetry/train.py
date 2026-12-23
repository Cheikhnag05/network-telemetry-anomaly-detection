"""Train and evaluate. Run: python -m telemetry.train"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

from .features import build_features
from .generate import corrupt, generate
from .validate import leakage_report, split_rejects

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPORTS = Path(__file__).resolve().parents[1] / "reports"
EMBARGO = pd.Timedelta(hours=48)  # longer than any feature lookback or incident


def make_model(seed: int = 0) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=8, max_features="sqrt",
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=seed)


def time_split(ts: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """60/20/20 split by time, with an embargo gap between the blocks."""
    lo, span = ts.min(), ts.max() - ts.min()
    a, b = lo + 0.6 * span, lo + 0.8 * span
    return ((ts <= a).to_numpy(), ((ts > a + EMBARGO) & (ts <= b)).to_numpy(),
            (ts > b + EMBARGO).to_numpy())


def best_threshold(y, p) -> float:
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
    return float(th[np.argmax(f1[:-1])])


def score(y, p, t) -> dict:
    hit = p >= t
    return {"precision": round(precision_score(y, hit, zero_division=0), 3),
            "recall": round(recall_score(y, hit), 3), "f1": round(f1_score(y, hit), 3),
            "pr_auc": round(average_precision_score(y, p), 3)}


def incident_metrics(df: pd.DataFrame, hit: np.ndarray) -> dict:
    """What an operations team asks: which incidents, how fast, how much noise."""
    d = df.assign(hit=hit)
    inc = d[d["incident_id"] >= 0]
    start = inc.groupby("incident_id")["ts"].min()
    first = inc[inc["hit"]].groupby("incident_id")["ts"].min()
    delay = (first - start.reindex(first.index)).dt.total_seconds() / 3600
    days = d["ts"].dt.normalize().nunique()
    return {"incidents": int(len(start)), "detected": int(len(first)),
            "detected_pct": round(100 * len(first) / len(start), 1),
            "median_delay_h": float(delay.median()),
            "false_alarm_hours_per_day": round(int((d["hit"] & (d["is_incident"] == 0)).sum()) / days, 1)}


def main() -> dict:
    REPORTS.mkdir(exist_ok=True)
    clean, log = generate()
    raw, injected = corrupt(clean)
    df, rejects = split_rejects(raw)
    X, y = build_features(df), df["is_incident"]
    tr, va, te = time_split(df["ts"])
    auc = leakage_report(X[tr], y[tr])

    med = X[tr].median()
    X = X.fillna(med)
    model = make_model().fit(X[tr], y[tr])
    t = best_threshold(y[va], model.predict_proba(X[va])[:, 1])
    p = model.predict_proba(X[te])[:, 1]

    # Baseline an analyst could write in one line: worst absolute z-score
    z = X[[c for c in X if c.endswith("_z24")]].abs().max(axis=1).to_numpy()
    tz = best_threshold(y[va], z[va])

    # The same model scored the wrong way: rows shuffled across time
    a, b = train_test_split(np.arange(len(X)), test_size=0.2, stratify=y, random_state=0)
    leaky = make_model().fit(X.iloc[a], y.iloc[a])
    shuffled = score(y.iloc[b], leaky.predict_proba(X.iloc[b])[:, 1], 0.5)

    m = {"rows_raw": len(raw), "rows_accepted": len(df),
         "rejects": rejects["reject_reason"].value_counts().to_dict(), "injected": injected,
         "test_rows": int(te.sum()), "test_incident_rate_pct": round(100 * float(y[te].mean()), 2),
         "threshold": round(t, 3),
         "random_forest": score(y[te], p, t), "zscore_baseline": score(y[te], z[te], tz),
         "random_forest_shuffled_split": shuffled,
         "incident_level": incident_metrics(df[te], p >= t),
         "incident_level_baseline": incident_metrics(df[te], z[te] >= tz),
         "strongest_single_feature": {auc.index[0]: round(float(auc.iloc[0]), 3)}}
    (REPORTS / "metrics.json").write_text(json.dumps(m, indent=2))
    joblib.dump({"model": model, "threshold": t, "median": med}, REPORTS / "model.joblib", compress=3)
    df[te].assign(score=p).to_parquet(REPORTS / "scored_test.parquet", index=False)

    imp = pd.Series(model.feature_importances_, X.columns).nlargest(10)[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, s, c in (("Random Forest", p, "#0b7285"), ("Z-score baseline", z[te], "#adb5bd")):
        pr, rc, _ = precision_recall_curve(y[te], s)
        ax[0].plot(rc, pr, color=c, lw=2, label=f"{name} (PR-AUC {average_precision_score(y[te], s):.2f})")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Later, unseen weeks", ylim=(0, 1.02))
    ax[0].legend(frameon=False, loc="center left", bbox_to_anchor=(0.06, 0.45), fontsize=9)
    ax[1].barh(imp.index, imp.values, color="#0b7285")
    ax[1].set_title("Top features (impurity importance)")
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS / "evaluation.png", dpi=130)
    print(json.dumps(m, indent=2))
    return m


if __name__ == "__main__":
    main()

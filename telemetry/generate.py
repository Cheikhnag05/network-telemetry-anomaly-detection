"""Synthetic hourly telemetry for a mobile network.

Everything here is simulated. The generator is deliberately *not* easy:

* incidents ramp up over hours instead of appearing as one extreme row,
* benign events (traffic surges, planned maintenance) move the same KPIs,
* some incidents are mild enough to be nearly invisible,
* the raw feed contains data-quality defects that must be quarantined.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KPIS = ["latency_ms", "packet_loss_pct", "throughput_mbps",
        "call_drop_rate_pct", "active_users", "signal_dbm"]

INCIDENT_TYPES = ("backhaul_congestion", "radio_degradation", "equipment_fault")


def generate(n_cells: int = 60, days: int = 120, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean telemetry with labels, incident log)."""
    rng = np.random.default_rng(seed)
    hours = days * 24
    ts = pd.date_range("2026-01-01", periods=hours, freq="h")
    hod, dow = ts.hour.to_numpy(), ts.dayofweek.to_numpy()
    daily = 1 + 0.55 * np.sin((hod - 9) * np.pi / 12)
    weekly = np.where(dow >= 5, 0.82, 1.0)

    frames, log = [], []
    for c in range(n_cells):
        cap = rng.uniform(0.7, 1.4)
        load = daily * weekly * cap * np.exp(rng.normal(0, 0.10, hours))

        # benign events: surges and maintenance look odd but are not incidents
        maint = np.zeros(hours)
        for s in rng.integers(0, hours - 12, rng.poisson(days / 20)):
            load[s:s + rng.integers(2, 6)] *= rng.uniform(1.4, 2.0)
        for s in rng.integers(0, hours - 12, rng.poisson(days / 30)):
            maint[s:s + rng.integers(2, 5)] = 1

        sev = {k: np.zeros(hours) for k in INCIDENT_TYPES}
        label = np.zeros(hours, dtype=int)
        incident = np.full(hours, -1)
        for s in np.sort(rng.integers(48, hours - 48, rng.poisson(days / 18))):
            dur = int(rng.integers(4, 30))
            if label[s - 6:s + dur + 6].any():
                continue
            kind = rng.choice(INCIDENT_TYPES)
            peak = rng.lognormal(0.0, 0.5)
            ramp = np.minimum(np.arange(1, dur + 1) / max(2, dur * 0.35), 1.0)
            sev[kind][s:s + dur] = peak * ramp
            label[s:s + dur] = 1
            incident[s:s + dur] = len(log)
            log.append((len(log), f"CELL-{c:03d}", kind, ts[s], ts[s + dur - 1], dur, round(peak, 3)))

        b, r, e = (sev[k] for k in INCIDENT_TYPES)
        n = lambda sd: rng.normal(0, sd, hours)
        frames.append(pd.DataFrame({
            "ts": ts, "cell_id": f"CELL-{c:03d}",
            "latency_ms": np.clip(28 + 14 * load + 16 * b + 5 * e + 12 * maint + n(4.5), 5, None),
            "packet_loss_pct": np.clip(0.35 + 0.25 * load + 0.55 * b + 0.45 * e + 0.5 * maint + n(0.22), 0, 100),
            "throughput_mbps": np.clip(95 * cap - 14 * load - 14 * b - 9 * r - 17 * e - 15 * maint + n(7), 1, None),
            "call_drop_rate_pct": np.clip(0.8 + 0.2 * load + 0.5 * r + 0.6 * e + 0.3 * maint + n(0.25), 0, 100),
            "active_users": np.clip(420 * load - 70 * e - 90 * maint + n(28), 0, None).round(),
            "signal_dbm": np.clip(-84 - 4.0 * r - 1.5 * e + n(2.2), -125, -45),
            "is_incident": label, "incident_id": incident,
        }))
    tel = pd.concat(frames, ignore_index=True)
    tel[KPIS] = tel[KPIS].round(3)
    cols = ["incident_id", "cell_id", "kind", "start", "end", "duration_h", "peak_severity"]
    return tel, pd.DataFrame(log, columns=cols)


def corrupt(tel: pd.DataFrame, seed: int = 11) -> tuple[pd.DataFrame, dict]:
    """Inject known feed defects and return (raw feed, counts injected)."""
    rng = np.random.default_rng(seed)
    raw = tel.copy()
    n = len(raw)
    pick = rng.permutation(n)
    k = {"duplicate_key": n // 400, "out_of_range": n // 800,
         "missing_kpi": n // 250, "null_key": n // 2000}
    a = np.cumsum([0, k["out_of_range"], k["missing_kpi"], k["null_key"], k["duplicate_key"]])
    raw.loc[pick[a[0]:a[1]], "packet_loss_pct"] = 999.0
    raw.loc[pick[a[1]:a[2]], "latency_ms"] = np.nan
    raw.loc[pick[a[2]:a[3]], "cell_id"] = None
    dupes = raw.loc[pick[a[3]:a[4]]]
    raw = pd.concat([raw, dupes], ignore_index=True).sample(frac=1, random_state=seed)
    return raw.reset_index(drop=True), k

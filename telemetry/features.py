"""Causal feature engineering: every feature at hour t uses data from hours <= t."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .generate import KPIS


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["cell_id", "ts"]).reset_index(drop=True)
    cell = df["cell_id"]
    out = {"hour_sin": np.sin(2 * np.pi * df["ts"].dt.hour / 24),
           "hour_cos": np.cos(2 * np.pi * df["ts"].dt.hour / 24),
           "is_weekend": (df["ts"].dt.dayofweek >= 5).astype(int)}
    for k in KPIS:
        g = df.groupby(cell)[k]
        prev = g.shift(1)                                    # baseline excludes the current hour
        roll = prev.groupby(cell).rolling(24, min_periods=12)
        mean = roll.mean().reset_index(level=0, drop=True)
        std = roll.std().reset_index(level=0, drop=True)
        out[k] = df[k]
        out[f"{k}_z24"] = (df[k] - mean) / std.clip(lower=1e-3)
        out[f"{k}_vs_yday"] = df[k] - g.shift(24)            # same hour, previous day
        out[f"{k}_mean3"] = (df[k] + prev + g.shift(2)) / 3  # persistence beats a one-hour blip
    return pd.DataFrame(out, index=df.index)

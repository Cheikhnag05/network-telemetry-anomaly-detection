from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from telemetry.features import build_features
from telemetry.generate import corrupt, generate
from telemetry.train import EMBARGO, incident_metrics, time_split
from telemetry.validate import SchemaError, check_schema, leakage_report, split_rejects

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data():
    clean, log = generate(n_cells=8, days=40)
    raw, injected = corrupt(clean)
    return clean, log, raw, injected


def test_generator_is_deterministic(data):
    pd.testing.assert_frame_equal(data[0], generate(n_cells=8, days=40)[0])


def test_every_injected_defect_is_quarantined(data):
    _, _, raw, injected = data
    ok, bad = split_rejects(raw)
    assert bad["reject_reason"].value_counts().to_dict() == injected
    assert len(ok) + len(bad) == len(raw)


def test_accepted_rows_are_unique_and_complete(data):
    ok, _ = split_rejects(data[2])
    assert not ok.duplicated(["cell_id", "ts"]).any()
    assert not ok.isna().any().any()


def test_schema_drift_fails_loudly(data):
    with pytest.raises(SchemaError):
        check_schema(data[0].drop(columns="latency_ms"))
    with pytest.raises(SchemaError):
        check_schema(data[0].assign(ts="2026-01-01"))


def test_features_never_look_ahead(data):
    """Changing the future must not change features in the past."""
    d = data[0]
    d = d[d["cell_id"] == "CELL-000"].reset_index(drop=True)
    changed = d.copy()
    changed.loc[500:, ["latency_ms", "throughput_mbps"]] *= 10
    a, b = build_features(d).iloc[:500], build_features(changed).iloc[:500]
    pd.testing.assert_frame_equal(a, b)


def test_features_do_not_cross_cells(data):
    X = build_features(data[0])
    first = data[0].sort_values(["cell_id", "ts"]).reset_index(drop=True).groupby("cell_id").head(1).index
    assert X.loc[first, "latency_ms_z24"].isna().all()


def test_label_columns_are_refused(data):
    d = data[0]
    with pytest.raises(ValueError, match="label-derived"):
        leakage_report(d[["latency_ms", "incident_id"]], d["is_incident"])


def test_disguised_leak_is_caught(data):
    d = data[0]
    X = pd.DataFrame({"latency_ms": d["latency_ms"], "ticket_flag": d["is_incident"] + 0.0})
    with pytest.raises(ValueError, match="possible leakage"):
        leakage_report(X, d["is_incident"])


def test_time_split_has_embargo(data):
    ts = data[0]["ts"]
    tr, va, te = time_split(ts)
    assert ts[va].min() - ts[tr].max() >= EMBARGO
    assert ts[te].min() - ts[va].max() >= EMBARGO


def test_incident_metrics_by_hand():
    d = pd.DataFrame({"ts": pd.date_range("2026-01-01", periods=6, freq="h"),
                      "incident_id": [-1, 0, 0, 0, -1, -1], "is_incident": [0, 1, 1, 1, 0, 0]})
    m = incident_metrics(d, np.array([0, 0, 0, 1, 1, 0], bool))
    assert (m["detected"], m["median_delay_h"], m["false_alarm_hours_per_day"]) == (1, 2.0, 1.0)


def test_dashboard_runs():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    app.sidebar.slider[0].set_value(0.2).run()
    assert not app.exception

"""Streamlit view of the scored hold-out period. Run: streamlit run app.py"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from telemetry.generate import KPIS
from telemetry.train import incident_metrics, score

R = Path(__file__).parent / "reports"
st.set_page_config(page_title="Network telemetry anomalies", layout="wide")


@st.cache_data
def load():
    return pd.read_parquet(R / "scored_test.parquet"), json.loads((R / "metrics.json").read_text())


df, m = load()
st.title("Network telemetry anomaly detection")
st.caption("Personal project on simulated data. Scores come from weeks the model never saw.")

t = st.sidebar.slider("Alert threshold", 0.05, 0.95, float(m["threshold"]), 0.01,
                      help="Lower catches more incidents and raises more false alarms.")
hit = (df["score"] >= t).to_numpy()
inc, s = incident_metrics(df, hit), score(df["is_incident"], df["score"].to_numpy(), t)

c = st.columns(4)
c[0].metric("Incidents detected", f"{inc['detected']} of {inc['incidents']}")
c[1].metric("Median delay", "n/a" if pd.isna(inc["median_delay_h"]) else f"{inc['median_delay_h']:.1f} h")
c[2].metric("False-alarm hours per day", inc["false_alarm_hours_per_day"])
c[3].metric("Precision / recall", f"{s['precision']:.0%} / {s['recall']:.0%}")

tab1, tab2, tab3 = st.tabs(["Cell explorer", "Triage list", "Data quality"])
with tab1:
    order = df[df["is_incident"] == 1].groupby("cell_id").size().sort_values(ascending=False).index
    a, b = st.columns(2)
    cell = a.selectbox("Cell", list(order) + sorted(set(df["cell_id"]) - set(order)))
    kpi = b.selectbox("KPI", KPIS)
    d = df[df["cell_id"] == cell]
    f = go.Figure()
    for _, g in d[d["incident_id"] >= 0].groupby("incident_id"):
        f.add_vrect(x0=g["ts"].min(), x1=g["ts"].max(), fillcolor="#f59f00", opacity=0.22, line_width=0)
    f.add_scatter(x=d["ts"], y=d[kpi], name=kpi, line=dict(color="#0b7285", width=1.4))
    al = d[d["score"] >= t]
    f.add_scatter(x=al["ts"], y=al[kpi], mode="markers", name="alert", marker=dict(color="#c92a2a", size=7))
    f.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), yaxis_title=kpi, legend=dict(orientation="h", y=1.1))
    st.plotly_chart(f, width="stretch")
    st.caption("Shaded bands are true incidents. Red dots are model alerts at the chosen threshold.")
with tab2:
    top = df[hit].groupby("cell_id").agg(alert_hours=("score", "size"), max_score=("score", "max"),
                                         first_alert=("ts", "min"), last_alert=("ts", "max"))
    st.dataframe(top.sort_values("alert_hours", ascending=False), width="stretch")
with tab3:
    st.write(f"{m['rows_raw']:,} rows received, {m['rows_accepted']:,} accepted, "
             f"{sum(m['rejects'].values()):,} quarantined.")
    st.dataframe(pd.DataFrame({"quarantined": m["rejects"], "defects injected": m["injected"]}))

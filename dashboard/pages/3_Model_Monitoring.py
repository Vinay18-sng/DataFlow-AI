
from pathlib import Path
import json

import streamlit as st

BASE = Path(r"D:\DataFlow-AI")
REPORT = BASE / "artifacts" / "monitoring_report.json"

st.set_page_config(
    page_title="DataFlow AI | Model Monitoring",
    page_icon="📊",
    layout="wide"
)

st.title("📊 DataFlow AI — Model Monitoring")

st.caption(
    "Historical replay monitoring | "
    "Forecast performance and load distribution"
)

if st.button("Refresh Report"):
    st.rerun()

if not REPORT.exists():
    st.warning(
        "Monitoring report not found. "
        "Run monitor_model.py first."
    )
    st.stop()

report = json.loads(
    REPORT.read_text(encoding="utf-8")
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "Forecast MAE",
    f"{report['current_batch_mae_mw']:.2f} MW"
)

c2.metric(
    "Forecast RMSE",
    f"{report['current_batch_rmse_mw']:.2f} MW"
)

c3.metric(
    "Load PSI",
    f"{report['load_psi']:.3f}"
)

st.divider()

st.subheader("Investigation Flags")

for flag in report["flags"]:
    if flag == "NO_THRESHOLD_EXCEEDED":
        st.success("No configured threshold exceeded.")
    else:
        st.warning(flag.replace("_", " ").title())

st.subheader("Monitoring Details")

st.json(report)

st.info(
    "Results are calculated from historical replay "
    "predictions. Input distribution changes may reflect "
    "seasonality or sampling differences, not necessarily "
    "model degradation."
)

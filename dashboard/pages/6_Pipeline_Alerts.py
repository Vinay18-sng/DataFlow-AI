
from pathlib import Path
from contextlib import closing
import json
import sqlite3

import pandas as pd
import streamlit as st

DB = Path("data/streaming/pipeline_monitor.db")

st.set_page_config(
    page_title="DataFlow AI | Pipeline Alerts",
    page_icon="🔔",
    layout="wide"
)

st.title("🔔 DataFlow AI — Pipeline Alerts")
st.caption("Historical Kafka event monitoring")

if st.button("Refresh"):
    st.rerun()

if not DB.exists():
    st.warning("Monitoring database not found.")
    st.info("Run src/monitoring/pipeline_alerts.py first.")
    st.stop()

with closing(sqlite3.connect(DB)) as connection:
    history = pd.read_sql_query(
        "SELECT * FROM snapshots ORDER BY id",
        connection
    )

if history.empty:
    st.info("No monitoring snapshots available.")
    st.stop()

latest = json.loads(
    history.iloc[-1]["metrics_json"]
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Events", latest["events"])
c2.metric("Readings", latest["readings"])
c3.metric("Forecasts", latest["forecasts"])
c4.metric("Fault Events", latest["issues"])

st.subheader("Investigation Alerts")

if latest.get("alerts"):
    for alert in latest["alerts"]:
        st.warning(alert)
else:
    st.success("No new fault-status alerts")

st.subheader("Event Outcomes")

counts = latest.get("status_counts", {})

if counts:
    st.bar_chart(
        pd.Series(counts, name="Events")
    )

st.subheader("Monitoring History")

history["timestamp_utc"] = pd.to_datetime(
    history["timestamp_utc"], utc=True
)

st.line_chart(
    history.set_index("timestamp_utc")[
        ["events", "forecasts", "issues"]
    ]
)

st.dataframe(
    history.tail(50),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "These metrics describe the historical fault "
    "simulation, not production live monitoring."
)

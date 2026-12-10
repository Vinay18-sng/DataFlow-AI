
from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st

BASE = Path(r"D:\DataFlow-AI")
DB = BASE / "data/streaming/reliability_test.db"

st.set_page_config(
    page_title="DataFlow AI | Reliability",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ DataFlow AI — Reliability Monitor")

st.caption(
    "Historical Kafka fault simulation and "
    "data-quality monitoring"
)

if st.button("Refresh Report"):
    st.rerun()

if not DB.exists():
    st.error("Reliability database not found.")
    st.stop()

with sqlite3.connect(DB) as connection:

    events = pd.read_sql_query(
        """
        SELECT
            event_timestamp,
            status,
            details,
            kafka_offset
        FROM processed_events
        ORDER BY kafka_offset
        """,
        connection
    )

    forecast_count = connection.execute(
        "SELECT COUNT(*) FROM forecasts"
    ).fetchone()[0]

    reading_count = connection.execute(
        "SELECT COUNT(*) FROM readings"
    ).fetchone()[0]

if events.empty:
    st.warning("No reliability events available.")
    st.stop()

issue_types = [
    "DUPLICATE",
    "CONFLICT",
    "GAP",
    "LATE_EVENT",
    "WEATHER_MISSING",
    "BAD_EVENT"
]

issues = events[events["status"].isin(issue_types)]

c1, c2, c3, c4 = st.columns(4)

c1.metric("Messages Processed", len(events))
c2.metric("Accepted Readings", reading_count)
c3.metric("Forecasts Generated", forecast_count)
c4.metric("Detected Issues", len(issues))

st.divider()

st.subheader("Event Processing Outcomes")

counts = events["status"].value_counts()

st.bar_chart(counts)

st.subheader("Detected Data Quality Issues")

if issues.empty:
    st.success("No issues recorded.")
else:
    st.dataframe(
        issues,
        use_container_width=True,
        hide_index=True
    )

st.subheader("Recent Processing Events")

st.dataframe(
    events.tail(50),
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "Download Reliability Report",
    data=events.to_csv(index=False),
    file_name="dataflow_reliability_report.csv",
    mime="text/csv"
)

st.info(
    "This dashboard displays controlled historical "
    "fault-injection tests. It is not a live operational "
    "incident monitoring service."
)

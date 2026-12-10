
from pathlib import Path
from contextlib import closing
import json
import sqlite3

import pandas as pd
import streamlit as st

BASE = Path(r"D:\DataFlow-AI")
DB_FILE = BASE / "data/streaming/performance_monitor.db"

st.set_page_config(
    page_title="DataFlow AI | Kafka Performance",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Kafka and Forecast Performance")

st.caption(
    "Historical replay monitoring | "
    "Consumer lag, MAE and RMSE"
)

if st.button("Refresh"):
    st.rerun()

if not DB_FILE.exists():
    st.warning("Run kafka_performance_monitor.py first.")
    st.stop()

with closing(sqlite3.connect(DB_FILE)) as db:
    df = pd.read_sql_query(
        "SELECT * FROM snapshots ORDER BY id",
        db
    )

if df.empty:
    st.info("No monitoring snapshots available.")
    st.stop()

df["timestamp_utc"] = pd.to_datetime(
    df["timestamp_utc"], utc=True
)

latest = df.iloc[-1]
details = json.loads(latest["details_json"])

c1, c2, c3, c4 = st.columns(4)

c1.metric("Readings", f"{latest['readings']:,}")
c2.metric("Forecasts", f"{latest['forecasts']:,}")

c3.metric(
    "MAE",
    f"{latest['mae_mw']:.2f} MW"
    if pd.notna(latest["mae_mw"]) else "N/A"
)

c4.metric(
    "Kafka Lag",
    f"{int(latest['kafka_lag']):,}"
    if pd.notna(latest["kafka_lag"]) else "Unavailable"
)

st.write(
    "Evaluated forecast observations:",
    int(latest["evaluated"])
)

if details["flags"]:
    for flag in details["flags"]:
        st.warning(flag.replace("_", " "))
else:
    st.success("No configured investigation flags")

st.subheader("Forecast Error History")

st.line_chart(
    df.set_index("timestamp_utc")[
        ["mae_mw", "rmse_mw"]
    ]
)

st.subheader("Kafka Consumer Lag History")

st.line_chart(
    df.set_index("timestamp_utc")[
        ["kafka_lag"]
    ]
)

st.subheader("Latest Monitoring Snapshot")
st.json(details)

st.info(
    "This is historical replay monitoring. A large "
    "consumer backlog may be intentional because "
    "the replay consumer processes limited batches."
)

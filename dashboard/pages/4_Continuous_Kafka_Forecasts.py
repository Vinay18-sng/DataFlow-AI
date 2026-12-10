
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(r"D:\DataFlow-AI")
DB_FILE = BASE / "data/streaming/live_forecasts.db"
TOPIC = "electricity-demand-full"

st.set_page_config(
    page_title="DataFlow AI | Continuous Kafka",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Continuous Kafka Forecasting")
st.caption(
    "Apache Kafka → Incremental Features → "
    "Random Forest → SQLite"
)

if st.button("Refresh Data"):
    st.rerun()

if not DB_FILE.exists():
    st.warning("Forecast database not found.")
    st.stop()

try:
    with sqlite3.connect(DB_FILE) as db:
        readings_count = db.execute(
            "SELECT COUNT(*) FROM readings WHERE topic = ?",
            (TOPIC,)
        ).fetchone()[0]

        forecasts = pd.read_sql_query(
            """
            SELECT
                timestamp,
                target_timestamp,
                current_load_mw,
                predicted_next_hour_mw
            FROM forecasts
            WHERE topic = ?
            ORDER BY timestamp
            """,
            db,
            params=(TOPIC,)
        )

except sqlite3.Error as error:
    st.error(f"Database error: {error}")
    st.stop()

if forecasts.empty:
    st.info("No forecasts available yet.")
    st.stop()

forecasts["timestamp"] = pd.to_datetime(
    forecasts["timestamp"], utc=True
)
forecasts["target_timestamp"] = pd.to_datetime(
    forecasts["target_timestamp"], utc=True
)

# Historical actual values are available for retrospective
# evaluation, but are not used as model prediction inputs.
actuals = forecasts[[
    "timestamp", "current_load_mw"
]].rename(columns={
    "timestamp": "target_timestamp",
    "current_load_mw": "actual_next_hour_mw"
})

forecasts = forecasts.merge(
    actuals,
    on="target_timestamp",
    how="left",
    validate="one_to_one"
)

# Last forecast may not have an actual next-hour value yet.
evaluated = forecasts.dropna(
    subset=["actual_next_hour_mw"]
).copy()

if not evaluated.empty:
    errors = (
        evaluated["actual_next_hour_mw"]
        - evaluated["predicted_next_hour_mw"]
    )
    mae = float(errors.abs().mean())
    rmse = float(np.sqrt(np.mean(errors ** 2)))
else:
    mae = None
    rmse = None

st.subheader("Pipeline Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Stored Events", f"{readings_count:,}")
c2.metric("Generated Forecasts", f"{len(forecasts):,}")
c3.metric(
    "Historical MAE",
    f"{mae:.2f} MW" if mae is not None else "N/A"
)
c4.metric(
    "Historical RMSE",
    f"{rmse:.2f} MW" if rmse is not None else "N/A"
)

st.divider()

st.subheader("Latest Forecast")

latest = forecasts.iloc[-1]

st.metric(
    "Predicted Next-Hour Demand",
    f"{latest['predicted_next_hour_mw']:,.2f} MW"
)

st.write(
    "Forecast target:",
    str(latest["target_timestamp"])
)

st.caption(
    "This is the latest prediction in the historical "
    "replay, not a forecast for the current real-world hour."
)

st.divider()

st.subheader("Electricity Demand Forecasts")

chart = forecasts.set_index("target_timestamp")[
    ["predicted_next_hour_mw", "actual_next_hour_mw"]
].rename(columns={
    "predicted_next_hour_mw": "Predicted Demand (MW)",
    "actual_next_hour_mw": "Observed Demand (MW)"
})

st.line_chart(chart, height=400)

st.subheader("Recent Forecast Records")

st.dataframe(
    forecasts.tail(50).sort_values(
        "timestamp", ascending=False
    ),
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "Download Forecast History",
    forecasts.to_csv(index=False),
    file_name="continuous_kafka_forecasts.csv",
    mime="text/csv"
)

st.info(
    "Historical simulation using archived electricity "
    "and weather data. Forecasts are generated incrementally "
    "from Kafka messages and evaluated retrospectively."
)

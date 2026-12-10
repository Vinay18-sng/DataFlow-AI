
from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st

BASE = Path(r"D:\DataFlow-AI")
DB = BASE / "data" / "streaming" / "stream_forecasts.db"

st.set_page_config(
    page_title="DataFlow AI | Kafka ML Monitor",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ DataFlow AI — Kafka ML Monitor")
st.caption(
    "Apache Kafka | Random Forest | SQLite | "
    "Historical next-hour electricity forecasting"
)

if st.button("Refresh Predictions"):
    st.rerun()

if not DB.exists():
    st.warning(
        "Forecast database not found. "
        "Run kafka_predictor.py first."
    )
    st.stop()

try:
    with sqlite3.connect(DB) as connection:
        df = pd.read_sql_query(
            """
            SELECT
                event_timestamp,
                target_timestamp,
                current_load_mw,
                actual_next_hour_mw,
                predicted_next_hour_mw,
                absolute_error_mw
            FROM forecasts
            ORDER BY target_timestamp
            """,
            connection
        )
except sqlite3.Error as error:
    st.error(f"Unable to read forecast database: {error}")
    st.stop()

if df.empty:
    st.info("No Kafka-generated predictions are stored yet.")
    st.stop()

df["event_timestamp"] = pd.to_datetime(
    df["event_timestamp"], utc=True
)

df["target_timestamp"] = pd.to_datetime(
    df["target_timestamp"], utc=True
)

df = df.sort_values("target_timestamp")

errors = (
    df["actual_next_hour_mw"]
    - df["predicted_next_hour_mw"]
)

mae = errors.abs().mean()
rmse = (errors.pow(2).mean()) ** 0.5

st.subheader("Forecast Monitoring")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Predictions", f"{len(df):,}")
c2.metric("MAE", f"{mae:.2f} MW")
c3.metric("RMSE", f"{rmse:.2f} MW")
c4.metric(
    "Latest Prediction",
    f"{df.iloc[-1]['predicted_next_hour_mw']:.1f} MW"
)

st.divider()

st.subheader("Actual vs Predicted Demand")

chart_df = df.set_index("target_timestamp")[
    ["actual_next_hour_mw", "predicted_next_hour_mw"]
]

chart_df = chart_df.rename(columns={
    "actual_next_hour_mw": "Actual Demand (MW)",
    "predicted_next_hour_mw": "Predicted Demand (MW)"
})

st.line_chart(chart_df, height=400)

st.subheader("Prediction Error Over Time")

error_df = df.set_index("target_timestamp")[
    ["absolute_error_mw"]
].rename(columns={
    "absolute_error_mw": "Absolute Error (MW)"
})

st.line_chart(error_df, height=250)

st.subheader("Kafka Prediction Records")

st.dataframe(
    df,
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "Download Kafka Predictions",
    data=df.to_csv(index=False),
    file_name="kafka_ml_predictions.csv",
    mime="text/csv"
)

st.info(
    "Historical replay demonstration: predictions use "
    "precomputed test-set features. This page is not "
    "yet a live operational forecasting service."
)


from pathlib import Path

import pandas as pd
import streamlit as st

BASE = Path(r"D:\DataFlow-AI")
FILE = (
    BASE / "data" / "streaming"
    / "stream_predictions.csv"
)

st.set_page_config(
    page_title="DataFlow AI | Streaming Forecasts",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ DataFlow AI — Streaming Forecasts")
st.caption(
    "Historical Kafka replay • Random Forest • "
    "Next-hour electricity demand"
)

if not FILE.exists():
    st.error("Prediction file not found.")
    st.info("Run stream_predictor.py first.")
    st.stop()

df = pd.read_csv(FILE)

required = [
    "timestamp",
    "target_timestamp",
    "target_next_hour",
    "predicted_next_hour_mw",
    "absolute_error_mw"
]

missing = [c for c in required if c not in df.columns]

if missing:
    st.error(f"Missing required columns: {missing}")
    st.stop()

df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

df["target_timestamp"] = pd.to_datetime(
    df["target_timestamp"], utc=True
)

df = df.sort_values("target_timestamp")

mae = df["absolute_error_mw"].mean()

rmse = (
    (
        df["target_next_hour"]
        - df["predicted_next_hour_mw"]
    ) ** 2
).mean() ** 0.5

st.subheader("Forecast Performance")

c1, c2, c3 = st.columns(3)

c1.metric("Predictions", f"{len(df):,}")
c2.metric("MAE", f"{mae:.2f} MW")
c3.metric("RMSE", f"{rmse:.2f} MW")

st.divider()

st.subheader("Actual vs Predicted Electricity Demand")

chart_data = df.set_index("target_timestamp")[
    ["target_next_hour", "predicted_next_hour_mw"]
].rename(columns={
    "target_next_hour": "Actual Load (MW)",
    "predicted_next_hour_mw": "Predicted Load (MW)"
})

st.line_chart(chart_data, height=400)

st.subheader("Absolute Forecast Error")

error_data = df.set_index("target_timestamp")[
    ["absolute_error_mw"]
].rename(columns={
    "absolute_error_mw": "Absolute Error (MW)"
})

st.line_chart(error_data, height=250)

st.subheader("Prediction Records")

st.dataframe(
    df[
        [
            "target_timestamp",
            "target_next_hour",
            "predicted_next_hour_mw",
            "absolute_error_mw"
        ]
    ],
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "Download Predictions CSV",
    data=df.to_csv(index=False),
    file_name="dataflow_stream_predictions.csv",
    mime="text/csv"
)

st.info(
    "These are historical replay predictions using "
    "precomputed Gold features, not live production forecasts."
)

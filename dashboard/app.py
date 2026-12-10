
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
TEST_FILE = BASE_DIR / "data" / "gold" / "test.csv"
PREDICTIONS_FILE = (
    BASE_DIR / "artifacts" / "test_predictions.csv"
)

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="DataFlow AI",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ DataFlow AI")
st.caption(
    "Electricity Demand Forecasting | "
    "Machine Learning | MLOps"
)

st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Select section",
    [
        "Overview",
        "Forecast Visualization",
        "Live API Test",
        "Model Performance"
    ]
)

# Verify backend availability
try:
    response = requests.get(
        f"{API_URL}/health", timeout=5
    )
    response.raise_for_status()
    health = response.json()
    api_ready = health.get("model_loaded", False)
except requests.RequestException:
    api_ready = False

if api_ready:
    st.sidebar.success("FastAPI Connected")
else:
    st.sidebar.error("FastAPI Disconnected")

@st.cache_data
def load_test_data():
    return pd.read_csv(
        TEST_FILE,
        parse_dates=["timestamp", "target_timestamp"]
    )

@st.cache_data
def load_predictions():
    return pd.read_csv(
        PREDICTIONS_FILE,
        parse_dates=["target_timestamp"]
    )

if page == "Overview":
    st.header("Project Overview")

    c1, c2, c3 = st.columns(3)
    c1.metric("Test MAE", "71.55 MW")
    c2.metric("Test RMSE", "97.55 MW")
    c3.metric("R² Score", "0.9952")

    st.subheader("Project Architecture")
    st.info(
        "Raw Data → Silver Layer → Gold Layer → "
        "Random Forest → FastAPI → Streamlit"
    )

    st.write(
        "DataFlow AI forecasts Austrian electricity "
        "demand one hour ahead using historical "
        "electricity consumption and weather data."
    )

    st.warning(
        "This is a historical forecasting prototype. "
        "Live data ingestion and production-time "
        "feature availability are not yet verified."
    )

elif page == "Forecast Visualization":
    st.header("Actual vs Predicted Electricity Demand")

    if not PREDICTIONS_FILE.exists():
        st.error("Test prediction file not found.")
        st.stop()

    df = load_predictions()

    hours = st.slider(
        "Number of observations",
        min_value=24,
        max_value=min(720, len(df)),
        value=168,
        step=24
    )

    chart_data = df.head(hours)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=chart_data["target_timestamp"],
        y=chart_data["target_next_hour"],
        mode="lines",
        name="Actual Demand"
    ))

    fig.add_trace(go.Scatter(
        x=chart_data["target_timestamp"],
        y=chart_data["predicted_load"],
        mode="lines",
        name="Predicted Demand"
    ))

    fig.update_layout(
        title="Electricity Demand Forecast",
        xaxis_title="Time (UTC)",
        yaxis_title="Demand (MW)",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

elif page == "Live API Test":
    st.header("Model Prediction via FastAPI")

    if not api_ready:
        st.error("Start your FastAPI server first.")
        st.stop()

    df = load_test_data()

    index = st.number_input(
        "Select historical test observation",
        min_value=0,
        max_value=len(df) - 1,
        value=0,
        step=1
    )

    sample = df.iloc[int(index)]

    st.write("Forecast timestamp:",
             sample["target_timestamp"])

    if st.button("Generate Prediction", type="primary"):
        try:
            info = requests.get(
                f"{API_URL}/model-info",
                timeout=10
            )
            info.raise_for_status()
            features = info.json()["features"]

            payload = {
                "features": {
                    name: float(sample[name])
                    for name in features
                }
            }

            response = requests.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=30
            )
            response.raise_for_status()

            prediction = response.json()[
                "predicted_load_mw"
            ]
            actual = float(
                sample["target_next_hour"]
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted MW", f"{prediction:.2f}")
            c2.metric("Actual MW", f"{actual:.2f}")
            c3.metric(
                "Absolute Error MW",
                f"{abs(actual-prediction):.2f}"
            )

            st.success("API prediction successful!")

        except (requests.RequestException, KeyError,
                ValueError) as error:
            st.error(f"Prediction failed: {error}")

elif page == "Model Performance":
    st.header("Final Historical Test Performance")

    results = pd.DataFrame({
        "Metric": ["MAE (MW)", "RMSE (MW)", "R²"],
        "Baseline": [257.5744, 342.1877, 0.9411],
        "Random Forest": [71.5462, 97.5500, 0.9952]
    })

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    st.metric(
        "MAE Improvement over Baseline",
        "72.22%"
    )

    st.caption(
        "Metrics are from the historical test dataset, "
        "not from live production forecasts."
    )

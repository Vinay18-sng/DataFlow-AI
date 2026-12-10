
from pathlib import Path
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = (
    BASE_DIR / "models" /
    "dataflow_random_forest_v1.joblib"
)

model_package = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Only load model artifacts that you trust
    model_package.update(joblib.load(MODEL_PATH))
    yield
    model_package.clear()


app = FastAPI(
    title="DataFlow AI Forecasting API",
    description="One-hour-ahead electricity demand prediction",
    version="1.0.0",
    lifespan=lifespan
)


class PredictionRequest(BaseModel):
    features: dict[str, float]


@app.get("/")
def home():
    return {
        "project": "DataFlow AI",
        "status": "running",
        "model": "Random Forest",
        "forecast_horizon": "1 hour"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": "model" in model_package
    }


@app.get("/model-info")
def model_info():
    return {
        "model": type(model_package["model"]).__name__,
        "feature_count": len(model_package["features"]),
        "features": model_package["features"]
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    required_features = model_package["features"]

    missing = [
        name for name in required_features
        if name not in request.features
    ]

    extra = [
        name for name in request.features
        if name not in required_features
    ]

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing,
                "unexpected_features": extra
            }
        )

    row = pd.DataFrame(
        [{name: request.features[name]
          for name in required_features}]
    )

    prediction = model_package["model"].predict(row)[0]

    return {
        "predicted_load_mw": round(float(prediction), 2),
        "forecast_horizon_hours": 1,
        "model": "RandomForestRegressor"
    }

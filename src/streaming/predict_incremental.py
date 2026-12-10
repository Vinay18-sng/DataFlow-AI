
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

BASE = Path(r"D:\DataFlow-AI")

MODEL_FILE = BASE / "models/dataflow_random_forest_v1.joblib"
FEATURE_FILE = BASE / "data/streaming/incremental_features.csv"
TEST_FILE = BASE / "data/gold/test.csv"
PREVIOUS_FILE = BASE / "data/streaming/independent_predictions.csv"
OUTPUT_FILE = BASE / "data/streaming/incremental_predictions.csv"

MAX_PREDICTIONS = 100

print("\n========== INCREMENTAL FORECASTING ==========")

# 1. Check model compatibility
if sklearn.__version__ != "1.6.1":
    raise RuntimeError(
        "Use .venv-model with scikit-learn 1.6.1"
    )

# 2. Load the trained model
bundle = joblib.load(MODEL_FILE)

model = bundle["model"]
features = list(bundle["features"])

if features != list(model.feature_names_in_):
    raise ValueError("Model feature order mismatch")

print("Model:", type(model).__name__)
print("Features:", len(features))

# 3. Load incrementally generated features
if not FEATURE_FILE.exists():
    raise FileNotFoundError(
        "Run incremental_features.py first"
    )

stream = pd.read_csv(FEATURE_FILE)
stream["timestamp"] = pd.to_datetime(
    stream["timestamp"], utc=True
)

if stream["timestamp"].duplicated().any():
    raise ValueError("Duplicate feature timestamps")

print("Incremental feature rows:", len(stream))

# 4. Read held-out target values for evaluation only
test = pd.read_csv(
    TEST_FILE,
    usecols=[
        "timestamp",
        "target_timestamp",
        "target_next_hour"
    ]
)

for column in ["timestamp", "target_timestamp"]:
    test[column] = pd.to_datetime(
        test[column], utc=True
    )

# 5. Match observations to their actual targets
merged = stream.merge(
    test,
    on="timestamp",
    how="inner",
    validate="one_to_one"
)

merged = merged.sort_values("timestamp")

print("Matched test records:", len(merged))

if len(merged) < MAX_PREDICTIONS:
    raise ValueError("Insufficient matching test records")

batch = merged.head(MAX_PREDICTIONS).copy()

# 6. Build model input
X = batch.loc[:, features]

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise ValueError("Invalid model input features")

# 7. Predict electricity demand
predictions = model.predict(X)

actual = batch["target_next_hour"].to_numpy(
    dtype=float
)

mae = mean_absolute_error(actual, predictions)
rmse = np.sqrt(
    mean_squared_error(actual, predictions)
)

# 8. Store results
results = pd.DataFrame({
    "timestamp": batch["timestamp"],
    "target_timestamp": batch["target_timestamp"],
    "actual_next_hour_mw": actual,
    "predicted_next_hour_mw": predictions,
    "absolute_error_mw": np.abs(
        actual - predictions
    )
})

OUTPUT_FILE.parent.mkdir(
    parents=True, exist_ok=True
)

results.to_csv(OUTPUT_FILE, index=False)

print("\n========== FORECAST SUMMARY ==========")
print("Predictions generated:", len(results))
print(f"MAE: {mae:.2f} MW")
print(f"RMSE: {rmse:.2f} MW")

# 9. Compare incremental predictions
# against previously verified batch predictions
if not PREVIOUS_FILE.exists():
    raise FileNotFoundError(
        "Previous prediction reference not found"
    )

previous = pd.read_csv(PREVIOUS_FILE)

previous["timestamp"] = pd.to_datetime(
    previous["timestamp"], utc=True
)

comparison = results.merge(
    previous[[
        "timestamp",
        "predicted_next_hour_mw"
    ]],
    on="timestamp",
    how="inner",
    suffixes=("_incremental", "_batch"),
    validate="one_to_one"
)

if len(comparison) != len(results):
    raise ValueError(
        "Prediction timestamps do not match"
    )

difference = np.abs(
    comparison["predicted_next_hour_mw_incremental"]
    - comparison["predicted_next_hour_mw_batch"]
)

matched = np.allclose(
    comparison["predicted_next_hour_mw_incremental"],
    comparison["predicted_next_hour_mw_batch"],
    atol=1e-5,
    rtol=0
)

print("\n========== PREDICTION PARITY ==========")
print("Compared:", len(comparison))
print("Maximum difference:", difference.max())
print("Status:", "PASSED" if matched else "MISMATCH")

print("\nOutput:", OUTPUT_FILE)

if not matched:
    raise RuntimeError(
        "Incremental and batch predictions differ"
    )

print("Incremental forecasting completed!")


from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE = Path(r"D:\DataFlow-AI")

MODEL_FILE = BASE / "models" / "dataflow_random_forest_v1.joblib"
STREAM_FILE = BASE / "data" / "streaming" / "stream_features.csv"
TEST_FILE = BASE / "data" / "gold" / "test.csv"
OUTPUT_FILE = BASE / "data" / "streaming" / "independent_predictions.csv"

MAX_PREDICTIONS = 100

print("\n========== INDEPENDENT STREAM FORECASTING ==========")

# 1. Verify the model's original scikit-learn version
if sklearn.__version__ != "1.6.1":
    raise RuntimeError(
        "Use the .venv-model environment with scikit-learn 1.6.1"
    )

# 2. Load the previously trained Random Forest
bundle = joblib.load(MODEL_FILE)

model = bundle["model"]
features = list(bundle["features"])

if features != list(model.feature_names_in_):
    raise ValueError("Model feature order mismatch")

print("Model:", type(model).__name__)
print("Model features:", len(features))

# 3. Load features reconstructed from Kafka/SQLite
stream = pd.read_csv(STREAM_FILE)

stream["timestamp"] = pd.to_datetime(
    stream["timestamp"], utc=True
)

if stream["timestamp"].duplicated().any():
    raise ValueError("Duplicate stream feature timestamps")

print("Reconstructed feature rows:", len(stream))

# 4. Read historical test targets for evaluation only
test = pd.read_csv(
    TEST_FILE,
    usecols=[
        "timestamp",
        "target_timestamp",
        "target_next_hour"
    ]
)

test["timestamp"] = pd.to_datetime(
    test["timestamp"], utc=True
)

test["target_timestamp"] = pd.to_datetime(
    test["target_timestamp"], utc=True
)

if test["timestamp"].duplicated().any():
    raise ValueError("Duplicate test timestamps")

# 5. Join stream features with test targets
merged = stream.merge(
    test,
    on="timestamp",
    how="inner",
    validate="one_to_one"
)

merged = merged.sort_values("timestamp")

if merged.empty:
    raise ValueError("No matching test timestamps")

print("Matching test observations:", len(merged))

# 6. Select first 100 historical test observations
batch = merged.head(MAX_PREDICTIONS).copy()

# Model inputs come ONLY from reconstructed stream features
X = batch.loc[:, features]

if X.isna().any().any():
    raise ValueError("Missing model input features")

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise ValueError("Invalid model feature values")

# 7. Predict next-hour electricity demand
predictions = model.predict(X)

actual = batch["target_next_hour"].to_numpy(
    dtype=float
)

mae = mean_absolute_error(actual, predictions)

rmse = np.sqrt(
    mean_squared_error(actual, predictions)
)

# 8. Save independently generated predictions
results = pd.DataFrame({
    "timestamp": batch["timestamp"],
    "target_timestamp": batch["target_timestamp"],
    "current_load_mw": batch["load_current"],
    "actual_next_hour_mw": actual,
    "predicted_next_hour_mw": predictions,
    "absolute_error_mw": np.abs(actual - predictions)
})

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

results.to_csv(OUTPUT_FILE, index=False)

print("\n========== FORECAST SUMMARY ==========")
print("Predictions generated:", len(results))
print(f"MAE: {mae:.2f} MW")
print(f"RMSE: {rmse:.2f} MW")

print("\nFirst five predictions:")
print(results.head().to_string(index=False))

# 9. Compare against previous forecasting results
previous_file = (
    BASE / "data" / "streaming"
    / "stream_predictions.csv"
)

if previous_file.exists():
    previous = pd.read_csv(previous_file)

    previous["timestamp"] = pd.to_datetime(
        previous["timestamp"], utc=True
    )

    comparison = results.merge(
        previous[
            ["timestamp", "predicted_next_hour_mw"]
        ],
        on="timestamp",
        suffixes=("_independent", "_previous"),
        validate="one_to_one"
    )

    if len(comparison) != len(results):
        raise ValueError(
            "Previous prediction file does not cover "
            "all 100 test timestamps"
        )

    differences = np.abs(
        comparison["predicted_next_hour_mw_independent"]
        - comparison["predicted_next_hour_mw_previous"]
    )

    print("\n========== PREDICTION PARITY ==========")
    print("Compared predictions:", len(comparison))
    print("Maximum difference:", differences.max())

    if np.allclose(
        comparison["predicted_next_hour_mw_independent"],
        comparison["predicted_next_hour_mw_previous"],
        rtol=0,
        atol=1e-5
    ):
        print("Prediction parity: PASSED")
    else:
        print("Prediction parity: MISMATCH")
        raise ValueError("Independent predictions differ")

print("\nSaved:", OUTPUT_FILE)
print("Independent forecasting test completed!")

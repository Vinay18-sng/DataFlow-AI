
from pathlib import Path
import sqlite3

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

BASE = Path(r"D:\DataFlow-AI")

MODEL_FILE = BASE / "models" / "dataflow_random_forest_v1.joblib"
DB_FILE = BASE / "data" / "streaming" / "electricity_events.db"
TEST_FILE = BASE / "data" / "gold" / "test.csv"

OUTPUT_FILE = (
    BASE / "data" / "streaming"
    / "stream_predictions.csv"
)

TOPIC_PREFIX = "electricity-demand-full:"
MAX_PREDICTIONS = 100

print("\n========== DATAFLOW AI STREAM PREDICTOR ==========")

# 1. Verify compatible model environment
if sklearn.__version__ != "1.6.1":
    raise RuntimeError(
        "This model requires scikit-learn 1.6.1. "
        f"Current version: {sklearn.__version__}"
    )

# 2. Load model bundle
bundle = joblib.load(MODEL_FILE)

model = bundle["model"]
features = list(bundle["features"])

if features != list(model.feature_names_in_):
    raise ValueError("Model feature order mismatch")

if len(features) != 23:
    raise ValueError("Expected exactly 23 features")

print("Model:", type(model).__name__)
print("Features:", len(features))

# 3. Read the Kafka-consumed observations from SQLite
with sqlite3.connect(DB_FILE) as connection:
    events = pd.read_sql_query(
        """
        SELECT
            timestamp,
            actual_load_mw,
            forecast_load_mw
        FROM electricity_events
        WHERE substr(event_id, 1, ?) = ?
        ORDER BY timestamp
        """,
        connection,
        params=(len(TOPIC_PREFIX), TOPIC_PREFIX)
    )

if events.empty:
    raise ValueError(
        "No electricity-demand-full events found in SQLite"
    )

events["timestamp"] = pd.to_datetime(
    events["timestamp"],
    utc=True,
    errors="raise"
)

events = events.rename(
    columns={"actual_load_mw": "kafka_actual_load"}
)

print("Kafka/SQLite records:", len(events))

# 4. Read untouched test-set Gold features
test = pd.read_csv(TEST_FILE)

test["timestamp"] = pd.to_datetime(
    test["timestamp"],
    utc=True,
    errors="raise"
)

test["target_timestamp"] = pd.to_datetime(
    test["target_timestamp"],
    utc=True,
    errors="raise"
)

# 5. Match Kafka observations to engineered features
merged = test.merge(
    events[["timestamp", "kafka_actual_load"]],
    on="timestamp",
    how="inner",
    validate="one_to_one"
)

merged = merged.sort_values("timestamp")

if merged.empty:
    raise ValueError(
        "No matching timestamps between Kafka data "
        "and the test dataset"
    )

# Confirm the Gold current load matches the Kafka load
differences = (
    merged["load_current"]
    - merged["kafka_actual_load"]
).abs()

if not np.allclose(
    merged["load_current"],
    merged["kafka_actual_load"],
    atol=1e-6,
    rtol=0
):
    raise ValueError(
        "Kafka and Gold electricity values do not match. "
        f"Maximum difference: {differences.max()}"
    )

# Use only the first 100 matching test observations
batch = merged.head(MAX_PREDICTIONS).copy()

# 6. Prepare exact 23-feature model input
X = batch.loc[:, features].copy()

if X.isna().any().any():
    raise ValueError("Missing prediction features")

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise ValueError("Non-finite prediction features")

# 7. Generate next-hour predictions
predictions = model.predict(X)

batch["predicted_next_hour_mw"] = predictions

# 8. Calculate historical evaluation metrics
actual = batch["target_next_hour"].to_numpy(
    dtype=float
)

mae = mean_absolute_error(actual, predictions)
rmse = np.sqrt(
    mean_squared_error(actual, predictions)
)

# 9. Save predictions
OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

result = batch[
    [
        "timestamp",
        "target_timestamp",
        "kafka_actual_load",
        "target_next_hour",
        "predicted_next_hour_mw"
    ]
].copy()

result["absolute_error_mw"] = (
    result["target_next_hour"]
    - result["predicted_next_hour_mw"]
).abs()

result.to_csv(OUTPUT_FILE, index=False)

print("\n========== PREDICTION SUMMARY ==========")
print("Historical events available:", len(events))
print("Matched test observations:", len(merged))
print("Predictions generated:", len(result))
print(f"Batch MAE: {mae:.2f} MW")
print(f"Batch RMSE: {rmse:.2f} MW")
print("Saved to:", OUTPUT_FILE)

print("\nFirst five predictions:")
print(result.head().to_string(index=False))

print("\nPrediction test completed!")

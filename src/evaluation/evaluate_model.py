
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(r"D:\DataFlow-AI")

MODEL_PATH = (
    BASE_DIR / "models" /
    "dataflow_random_forest_v1.joblib"
)

TEST_PATH = BASE_DIR / "data" / "gold" / "test.csv"

# Load trusted trained model
package = joblib.load(MODEL_PATH)

model = package["model"]
features = package["features"]

# Load untouched test dataset
test = pd.read_csv(TEST_PATH)

X_test = test[features]
y_test = test["target_next_hour"]

# Random Forest predictions
predictions = model.predict(X_test)

# Simple persistence baseline
baseline = test["load_current"]

def evaluate(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }

rf_results = evaluate(y_test, predictions)
baseline_results = evaluate(y_test, baseline)

print("\n========== FINAL TEST EVALUATION ==========")

results = pd.DataFrame({
    "Baseline": baseline_results,
    "Random Forest": rf_results
})

print(results.round(4))

improvement = (
    (baseline_results["MAE"] - rf_results["MAE"])
    / baseline_results["MAE"]
) * 100

print(f"\nRandom Forest MAE improvement: {improvement:.2f}%")

# Save predictions for monitoring and visualization
output = test[[
    "timestamp",
    "target_timestamp",
    "target_next_hour"
]].copy()

output["predicted_load"] = predictions
output["absolute_error"] = abs(
    output["target_next_hour"] - output["predicted_load"]
)

ARTIFACTS = BASE_DIR / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)

output.to_csv(
    ARTIFACTS / "test_predictions.csv",
    index=False
)

print("\nTest predictions saved successfully!")


from pathlib import Path
from datetime import datetime, timezone
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE = Path(r"D:\DataFlow-AI")

TRAIN_FILE = BASE / "data/gold/train.csv"
VAL_FILE = BASE / "data/gold/validation.csv"
ORIGINAL_FILE = BASE / "models/dataflow_random_forest_v1.joblib"

CANDIDATE_FILE = BASE / "models/dataflow_random_forest_candidate_v2.joblib"
REPORT_FILE = BASE / "artifacts/retraining_candidate_v2.json"

if sklearn.__version__ != "1.6.1":
    raise RuntimeError(
        "Use .venv-model with scikit-learn 1.6.1"
    )

print("\n========== DATAFLOW AI RETRAINING ==========")

# Load trusted original model and feature order.
original_bundle = joblib.load(ORIGINAL_FILE)
original_model = original_bundle["model"]
features = list(original_bundle["features"])
target = original_bundle["target"]

if features != list(original_model.feature_names_in_):
    raise ValueError("Original feature order mismatch")

# Read chronological train and validation data.
train = pd.read_csv(TRAIN_FILE)
validation = pd.read_csv(VAL_FILE)

for frame in (train, validation):
    frame["timestamp"] = pd.to_datetime(
        frame["timestamp"], utc=True
    )

train = train.sort_values("timestamp")
validation = validation.sort_values("timestamp")

if train["timestamp"].max() >= validation["timestamp"].min():
    raise ValueError("Train/validation periods overlap")

X_train = train[features]
y_train = train[target]

X_val = validation[features]
y_val = validation[target]

for name, frame in [
    ("X_train", X_train),
    ("X_val", X_val)
]:
    if not np.isfinite(
        frame.to_numpy(dtype=float)
    ).all():
        raise ValueError(f"Invalid values in {name}")

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Feature count:", len(features))
print("Target:", target)

# Existing model: validation comparison only.
old_predictions = original_model.predict(X_val)

old_mae = mean_absolute_error(
    y_val, old_predictions
)

old_rmse = np.sqrt(
    mean_squared_error(y_val, old_predictions)
)

# Candidate hyperparameters.
params = {
    "n_estimators": 120,
    "max_depth": 18,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": 2
}

candidate = RandomForestRegressor(**params)
candidate.fit(X_train, y_train)

new_predictions = candidate.predict(X_val)

new_mae = mean_absolute_error(
    y_val, new_predictions
)

new_rmse = np.sqrt(
    mean_squared_error(y_val, new_predictions)
)

improvement_pct = (
    (old_mae - new_mae) / old_mae * 100
)

# Require a meaningful validation improvement.
min_improvement_pct = 2.0

eligible_for_review = (
    improvement_pct >= min_improvement_pct
    and new_rmse <= old_rmse
)

# Save candidate separately. Never overwrite v1.
CANDIDATE_FILE.parent.mkdir(
    parents=True, exist_ok=True
)

candidate_bundle = {
    "model": candidate,
    "features": features,
    "target": target,
    "prediction_horizon_hours": 1,
    "validation_mae": float(new_mae),
    "validation_rmse": float(new_rmse),
    "sklearn_version": sklearn.__version__,
    "training_parameters": params
}

joblib.dump(candidate_bundle, CANDIDATE_FILE)

report = {
    "created_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "dataset": "OPSD Austria historical electricity",
    "evaluation_split": "validation",
    "training_rows": len(train),
    "validation_rows": len(validation),
    "feature_count": len(features),
    "sklearn_version": sklearn.__version__,
    "parameters": params,
    "original_validation_mae_mw": float(old_mae),
    "original_validation_rmse_mw": float(old_rmse),
    "candidate_validation_mae_mw": float(new_mae),
    "candidate_validation_rmse_mw": float(new_rmse),
    "mae_improvement_pct": float(improvement_pct),
    "eligible_for_review": bool(eligible_for_review),
    "automatic_deployment": False
}

REPORT_FILE.parent.mkdir(
    parents=True, exist_ok=True
)

REPORT_FILE.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print("\n========== RETRAINING RESULTS ==========")
print(f"Original validation MAE: {old_mae:.2f} MW")
print(f"Candidate validation MAE: {new_mae:.2f} MW")
print(f"Original validation RMSE: {old_rmse:.2f} MW")
print(f"Candidate validation RMSE: {new_rmse:.2f} MW")
print(f"MAE improvement: {improvement_pct:.2f}%")

print(
    "Eligible for further review:",
    eligible_for_review
)

print("Candidate saved:", CANDIDATE_FILE)
print("Report saved:", REPORT_FILE)
print("Original model unchanged.")

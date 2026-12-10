
from pathlib import Path
import joblib
import pandas as pd
import sklearn

model_path = Path("models/dataflow_random_forest_v1.joblib")

artifact = joblib.load(model_path)

print("\n========== MODEL INSPECTION ==========")
print("Local scikit-learn:", sklearn.__version__)
print("Saved object type:", type(artifact).__name__)

if isinstance(artifact, dict):
    print("\nSaved dictionary contents:")
    for key, value in artifact.items():
        print(f"  {key}: {type(value).__name__}")

    # Identify a trained estimator without assuming its key
    candidates = [
        (key, value)
        for key, value in artifact.items()
        if hasattr(value, "predict")
        and hasattr(value, "n_features_in_")
    ]

    if not candidates:
        raise ValueError(
            "No trained estimator found in the dictionary."
        )

    selected_key, model = candidates[0]
    print("\nEstimator key:", selected_key)
else:
    model = artifact

print("Estimator type:", type(model).__name__)
print("Expected feature count:", model.n_features_in_)

if hasattr(model, "feature_names_in_"):
    features = list(model.feature_names_in_)
    print("\nModel feature names:")
    for i, feature in enumerate(features, start=1):
        print(f"{i}. {feature}")
else:
    print("\nModel does not store feature names.")
    print("Check the training metadata and Gold dataset.")

print("\nGold dataset columns:")
gold = pd.read_csv(
    "data/gold/forecast_features.csv",
    nrows=2
)

for column in gold.columns:
    print(column)

print("\nInspection completed.")

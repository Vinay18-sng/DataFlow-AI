
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

BASE_DIR = Path(r"D:\DataFlow-AI")

MODEL_PATH = (
    BASE_DIR / "models" /
    "dataflow_random_forest_v1.joblib"
)

DATA_PATH = (
    BASE_DIR / "data" / "gold" /
    "test.csv"
)

# Load only trusted model files
package = joblib.load(MODEL_PATH)

model = package["model"]
features = package["features"]

# Load one test observation
df = pd.read_csv(DATA_PATH)

sample = df.iloc[[0]].copy()

# Ensure exactly the training features
X = sample[features]

# Predict next-hour electricity demand
prediction = model.predict(X)[0]

actual = sample["target_next_hour"].iloc[0]

print("\n========== DATAFLOW AI PREDICTION ==========")

print("Prediction timestamp:",
      sample["target_timestamp"].iloc[0])

print(f"Predicted load: {prediction:.2f} MW")
print(f"Actual load: {actual:.2f} MW")

print(f"Absolute error: {abs(actual-prediction):.2f} MW")

print("\nPrediction test completed successfully!")

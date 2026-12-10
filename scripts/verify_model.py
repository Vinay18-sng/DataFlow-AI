
from pathlib import Path
import joblib

BASE_DIR = Path(r"D:\DataFlow-AI")

MODEL_PATH = (
    BASE_DIR / "models"
    / "dataflow_random_forest_v1.joblib"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file missing: {MODEL_PATH}"
    )

# Load only model files you created or trust
package = joblib.load(MODEL_PATH)

model = package["model"]
features = package["features"]

print("\n========== DATAFLOW AI MODEL ==========")
print("Model type:", type(model).__name__)
print("Number of features:", len(features))
print("Prediction horizon:",
      package["prediction_horizon_hours"], "hour")

print("\nModel verification successful!")

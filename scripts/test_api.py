
from pathlib import Path
import requests
import pandas as pd

BASE_DIR = Path(r"D:\DataFlow-AI")

TEST_FILE = BASE_DIR / "data" / "gold" / "test.csv"

API_URL = "http://127.0.0.1:8000"

# Load a test observation
df = pd.read_csv(TEST_FILE)
sample = df.iloc[0]

# Get expected feature names from the API
info_response = requests.get(
    f"{API_URL}/model-info",
    timeout=30
)
info_response.raise_for_status()

features = info_response.json()["features"]

# Build prediction request
payload = {
    "features": {
        feature: float(sample[feature])
        for feature in features
    }
}

# Send request to FastAPI
response = requests.post(
    f"{API_URL}/predict",
    json=payload,
    timeout=30
)
response.raise_for_status()

result = response.json()

predicted = result["predicted_load_mw"]
actual = float(sample["target_next_hour"])

print("\n========== DATAFLOW AI API TEST ==========")

print("Prediction timestamp:",
      sample["target_timestamp"])

print(f"Predicted demand: {predicted:.2f} MW")
print(f"Actual demand: {actual:.2f} MW")
print(f"Absolute error: {abs(actual-predicted):.2f} MW")

print("\nFastAPI prediction successful!")

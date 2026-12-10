
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

BASE = Path(r"D:\DataFlow-AI")

DB_FILE = BASE / "data/streaming/live_forecasts.db"
REFERENCE_FILE = BASE / "data/streaming/stream_features.csv"
MODEL_FILE = BASE / "models/dataflow_random_forest_v1.joblib"

import joblib

bundle = joblib.load(MODEL_FILE)
model = bundle["model"]
features = list(bundle["features"])

with sqlite3.connect(DB_FILE) as db:
    live = pd.read_sql_query(
        """
        SELECT timestamp, predicted_next_hour_mw
        FROM forecasts
        WHERE topic = 'electricity-demand-full'
        ORDER BY timestamp
        """,
        db
    )

reference = pd.read_csv(REFERENCE_FILE)

live["timestamp"] = pd.to_datetime(
    live["timestamp"], utc=True
)
reference["timestamp"] = pd.to_datetime(
    reference["timestamp"], utc=True
)

matched = live.merge(
    reference,
    on="timestamp",
    how="inner",
    validate="one_to_one"
)

if matched.empty:
    raise ValueError("No matching forecast timestamps found")

expected = model.predict(matched[features])
actual = matched["predicted_next_hour_mw"].to_numpy()

differences = np.abs(actual - expected)

print("\n========== LIVE PREDICTION PARITY ==========")
print("Stored live forecasts:", len(live))
print("Matching reference rows:", len(matched))
print("Maximum prediction difference:", differences.max())

if np.allclose(actual, expected, atol=1e-5, rtol=0):
    print("Status: PASSED")
else:
    print("Status: MISMATCH")
    raise ValueError("Live predictions differ from reference")

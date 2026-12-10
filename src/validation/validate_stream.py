
from pathlib import Path
import pandas as pd

BASE = Path(r"D:\DataFlow-AI")

FILE = (
    BASE / "data" / "streaming"
    / "electricity_events_100.csv"
)
df = pd.read_csv(FILE)

print("\n========== STREAM QUALITY REPORT ==========")

print("Total records:", len(df))
print("Columns:", df.columns.tolist())

required = [
    "event_type",
    "timestamp",
    "actual_load_mw",
    "forecast_load_mw"
]

missing_columns = [
    column for column in required
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

# Parse and validate timestamps
timestamps = pd.to_datetime(
    df["timestamp"],
    utc=True,
    errors="coerce"
)

print("Invalid timestamps:", timestamps.isna().sum())

# Check missing measurements
print("\nMissing values:")
print(df[required].isna().sum())

# Check negative values
negative_loads = (
    (df["actual_load_mw"] < 0) |
    (df["forecast_load_mw"] < 0)
).sum()

print("\nNegative load records:", negative_loads)

# Detect duplicate timestamp events
duplicates = df["timestamp"].duplicated().sum()
print("Duplicate timestamps:", duplicates)

# Ensure chronological event order
is_ordered = timestamps.is_monotonic_increasing
print("Chronological order:", is_ordered)

print("\nStream validation completed!")


from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

BASE = Path(r"D:\DataFlow-AI")

DB_FILE = BASE / "data/streaming/electricity_events.db"
WEATHER_FILE = BASE / "data/silver/weather_clean.csv"
GOLD_FILE = BASE / "data/gold/forecast_features.csv"

OUTPUT_FILE = (
    BASE / "data/streaming/stream_features.csv"
)

TOPIC_PREFIX = "electricity-demand-full:"

FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "load_current",
    "load_lag_1",
    "load_lag_2",
    "load_lag_3",
    "load_lag_24",
    "load_lag_48",
    "load_lag_168",
    "rolling_mean_24",
    "rolling_std_24",
    "rolling_mean_168",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "cloud_cover"
]

print("\n========== STREAM FEATURE ENGINEERING ==========")

# 1. Read historical events consumed from Kafka
with sqlite3.connect(DB_FILE) as connection:
    electricity = pd.read_sql_query(
        """
        SELECT timestamp, actual_load_mw
        FROM electricity_events
        WHERE substr(event_id, 1, ?) = ?
        """,
        connection,
        params=(len(TOPIC_PREFIX), TOPIC_PREFIX)
    )

electricity["timestamp"] = pd.to_datetime(
    electricity["timestamp"],
    utc=True
)

electricity = electricity.sort_values("timestamp")

if electricity["timestamp"].duplicated().any():
    raise ValueError("Duplicate electricity timestamps")

electricity = electricity.rename(
    columns={"actual_load_mw": "load_current"}
)

print("Kafka/SQLite records:", len(electricity))

# 2. Load historical weather
weather = pd.read_csv(WEATHER_FILE)

weather["timestamp"] = pd.to_datetime(
    weather["timestamp"],
    utc=True
)

weather_columns = [
    "timestamp",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "cloud_cover"
]

weather = weather[weather_columns]

if weather["timestamp"].duplicated().any():
    raise ValueError("Duplicate weather timestamps")

# 3. Join electricity with weather
df = electricity.merge(
    weather,
    on="timestamp",
    how="left",
    validate="one_to_one"
)

if df[weather_columns[1:]].isna().any().any():
    raise ValueError("Missing weather measurements")

df = df.sort_values("timestamp").reset_index(drop=True)

# 4. Check hourly timestamp continuity
time_difference = df["timestamp"].diff()

gaps = (
    time_difference.iloc[1:] != pd.Timedelta(hours=1)
).sum()

print("Non-hourly timestamp intervals:", gaps)

if gaps:
    raise ValueError(
        "Electricity timestamps are not continuous. "
        "Lags must be calculated using hourly timestamps."
    )

# 5. Generate time features
dt = df["timestamp"].dt

df["hour"] = dt.hour
df["day_of_week"] = dt.day_of_week
df["month"] = dt.month
df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

df["hour_sin"] = np.sin(
    2 * np.pi * df["hour"] / 24
)

df["hour_cos"] = np.cos(
    2 * np.pi * df["hour"] / 24
)

df["day_sin"] = np.sin(
    2 * np.pi * df["day_of_week"] / 7
)

df["day_cos"] = np.cos(
    2 * np.pi * df["day_of_week"] / 7
)

# 6. Generate load lag features
for hours in [1, 2, 3, 24, 48, 168]:
    df[f"load_lag_{hours}"] = (
        df["load_current"].shift(hours)
    )

# 7. Generate rolling statistics
# Initial hypothesis: windows include the current hour.
# The Gold parity test below must verify this.
df["rolling_mean_24"] = (
    df["load_current"]
    .rolling(window=24, min_periods=24)
    .mean()
)

df["rolling_std_24"] = (
    df["load_current"]
    .rolling(window=24, min_periods=24)
    .std()
)

df["rolling_mean_168"] = (
    df["load_current"]
    .rolling(window=168, min_periods=168)
    .mean()
)

# 8. Remove the warm-up rows with missing lags
df = df.dropna(subset=FEATURES).copy()

print("Engineered feature rows:", len(df))
print("Feature count:", len(FEATURES))

# 9. Compare independently generated features
# against the original Gold training pipeline.
gold = pd.read_csv(GOLD_FILE)

gold["timestamp"] = pd.to_datetime(
    gold["timestamp"],
    utc=True
)

comparison = df[
    ["timestamp"] + FEATURES
].merge(
    gold[["timestamp"] + FEATURES],
    on="timestamp",
    how="inner",
    suffixes=("_stream", "_gold"),
    validate="one_to_one"
)

if comparison.empty:
    raise ValueError("No matching Gold timestamps")

print("Rows available for comparison:", len(comparison))

print("\n========== FEATURE PARITY REPORT ==========")

all_features_match = True

for feature in FEATURES:
    actual = comparison[f"{feature}_stream"]
    expected = comparison[f"{feature}_gold"]

    differences = (actual - expected).abs()

    matched = np.allclose(
        actual,
        expected,
        rtol=1e-8,
        atol=1e-6,
        equal_nan=False
    )

    if not matched:
        all_features_match = False

    status = "PASS" if matched else "MISMATCH"

    print(
        f"{feature:24s} "
        f"{status:9s} "
        f"Max difference: {differences.max():.6f}"
    )

print("\n========== FINAL RESULT ==========")

if all_features_match:
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df[["timestamp"] + FEATURES].to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("Feature parity: PASSED")
    print("Saved:", OUTPUT_FILE)

else:
    print("Feature parity: NOT YET MATCHED")
    print(
        "Review src/features/build_features.py "
        "for the original feature formulas."
    )
    print("No prediction-ready feature file was saved.")

print("Feature engineering validation completed!")

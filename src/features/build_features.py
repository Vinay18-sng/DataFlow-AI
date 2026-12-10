
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(r"D:\DataFlow-AI")

INPUT_FILE = (
    BASE_DIR / "data" / "silver"
    / "electricity_weather_merged.csv"
)

GOLD_DIR = BASE_DIR / "data" / "gold"
GOLD_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = GOLD_DIR / "forecast_features.csv"

TARGET = "AT_load_actual_entsoe_transparency"

# 1. Load Silver Layer
df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["timestamp"]
)

df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

df = df.sort_values("timestamp").reset_index(drop=True)

if df["timestamp"].duplicated().any():
    raise ValueError("Duplicate timestamps detected")

# 2. Validate the hourly time series
df = df.set_index("timestamp")

full_index = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq="h",
    tz="UTC"
)

missing_hours = full_index.difference(df.index)
print("Missing hourly timestamps:", len(missing_hours))

# Insert missing hours without inventing load values
df = df.reindex(full_index)
df.index.name = "timestamp"

# 3. Time-based features
df["hour"] = df.index.hour
df["day_of_week"] = df.index.dayofweek
df["month"] = df.index.month
df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

# 4. Cyclical time encoding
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

# 5. Historical load features
# At time t, current and previous loads are available.
df["load_current"] = df[TARGET]

for lag in [1, 2, 3, 24, 48, 168]:
    df[f"load_lag_{lag}"] = df[TARGET].shift(lag)

# 6. Rolling features using only current/past loads
df["rolling_mean_24"] = (
    df[TARGET].rolling(window=24, min_periods=24).mean()
)

df["rolling_std_24"] = (
    df[TARGET].rolling(window=24, min_periods=24).std()
)

df["rolling_mean_168"] = (
    df[TARGET].rolling(window=168, min_periods=168).mean()
)

# 7. Weather available at prediction time t
weather_columns = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "cloud_cover"
]

# 8. Predict electricity demand at t + 1 hour
df["target_next_hour"] = df[TARGET].shift(-1)

# Keep target timestamp for auditing
df["target_timestamp"] = (
    df.index + pd.Timedelta(hours=1)
)

# 9. Select model features
feature_columns = [
    "hour", "day_of_week", "month", "is_weekend",
    "hour_sin", "hour_cos",
    "day_sin", "day_cos",
    "load_current",
    "load_lag_1", "load_lag_2", "load_lag_3",
    "load_lag_24", "load_lag_48", "load_lag_168",
    "rolling_mean_24", "rolling_std_24",
    "rolling_mean_168"
] + weather_columns

# 10. Create modelling dataset
model_df = df[
    feature_columns + [
        "target_timestamp",
        "target_next_hour"
    ]
].copy()

model_df = model_df.dropna(
    subset=feature_columns + ["target_next_hour"]
)

model_df = model_df.reset_index()

# 11. Validate one-hour forecasting target
assert (
    model_df["target_timestamp"]
    == model_df["timestamp"] + pd.Timedelta(hours=1)
).all()

assert not model_df[feature_columns].isna().any().any()

# 12. Save Gold Layer
model_df.to_csv(OUTPUT_FILE, index=False)

print("\n========== FEATURE ENGINEERING ==========")
print("Original records:", len(df))
print("Model-ready records:", len(model_df))
print("Number of input features:", len(feature_columns))
print("Date range:", model_df["timestamp"].min(),
      "to", model_df["timestamp"].max())
print("Missing values:", model_df.isna().sum().sum())
print("Saved to:", OUTPUT_FILE)

print("\nGold Layer creation completed!")

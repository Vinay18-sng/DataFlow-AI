
from pathlib import Path
import pandas as pd

BASE_DIR = Path(r"D:\DataFlow-AI")
SILVER_DIR = BASE_DIR / "data" / "silver"

electricity = pd.read_csv(
    SILVER_DIR / "electricity_clean.csv",
    usecols=[
        "timestamp",
        "AT_load_actual_entsoe_transparency",
        "AT_load_forecast_entsoe_transparency"
    ],
    parse_dates=["timestamp"]
)

weather = pd.read_csv(
    SILVER_DIR / "weather_clean.csv",
    parse_dates=["timestamp"]
)

# Ensure common UTC timestamps
for df in [electricity, weather]:
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True
    )

# Check timestamp uniqueness before merging
for name, df in [
    ("Electricity", electricity),
    ("Weather", weather)
]:
    if df["timestamp"].duplicated().any():
        raise ValueError(
            f"{name} contains duplicate timestamps"
        )

# Preserve electricity observations
merged = electricity.merge(
    weather,
    on="timestamp",
    how="left",
    validate="one_to_one",
    indicator=True
)

print("Electricity records:", len(electricity))
print("Weather records:", len(weather))
print("Merged records:", len(merged))

print("\nMerge results:")
print(merged["_merge"].value_counts())

print("\nMissing values:")
print(merged.isna().sum())

# Save without the merge indicator
merged = merged.drop(columns=["_merge"])

output_path = SILVER_DIR / "electricity_weather_merged.csv"
merged.to_csv(output_path, index=False)

print("\nSaved:", output_path)
print("\nWeather integration completed!")

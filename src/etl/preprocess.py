
from pathlib import Path
import pandas as pd

# Project directories
BASE_DIR = Path(r"D:\DataFlow-AI")
RAW_DIR = BASE_DIR / "data" / "raw"
SILVER_DIR = BASE_DIR / "data" / "silver"

SILVER_DIR.mkdir(parents=True, exist_ok=True)


def preprocess(input_file, output_file, name):
    print(f"\n========== {name} ==========")

    if not input_file.exists():
        print("File not found:", input_file)
        return

    df = pd.read_csv(input_file, low_memory=False)

    print("Original shape:", df.shape)
    print("Columns:", df.columns.tolist())

    timestamp_candidates = [
        "utc_timestamp", "timestamp",
        "datetime", "date", "time"
    ]

    timestamp_col = next(
        (col for col in timestamp_candidates if col in df.columns),
        None
    )

    if timestamp_col is None:
        print("Timestamp column not found.")
        return

    df[timestamp_col] = pd.to_datetime(
        df[timestamp_col],
        utc=True,
        errors="coerce"
    )

    df = df.dropna(subset=[timestamp_col])

    duplicates = df.duplicated(
        subset=[timestamp_col]
    ).sum()

    print("Duplicate timestamps:", duplicates)

    df = df.drop_duplicates(subset=[timestamp_col])
    df = df.sort_values(timestamp_col)

    df = df.rename(
        columns={timestamp_col: "timestamp"}
    )

    df.to_csv(output_file, index=False)

    print("Cleaned shape:", df.shape)
    print("Saved:", output_file)


preprocess(
    RAW_DIR / "opsd_energy_hourly.csv",
    SILVER_DIR / "electricity_clean.csv",
    "ELECTRICITY DATA"
)

preprocess(
    RAW_DIR / "vienna_weather_hourly.csv",
    SILVER_DIR / "weather_clean.csv",
    "WEATHER DATA"
)

print("\nPreprocessing completed successfully!")

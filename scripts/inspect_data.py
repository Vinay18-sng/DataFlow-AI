
from pathlib import Path
import pandas as pd

# Define the correct project directory
BASE_DIR = Path(r"D:\DataFlow-AI")
DATA_DIR = BASE_DIR / "data" / "raw"

datasets = {
    "Electricity": DATA_DIR / "opsd_energy_hourly.csv",
    "Weather": DATA_DIR / "vienna_weather_hourly.csv"
}

for name, path in datasets.items():
    print("\n" + "=" * 50)
    print(name.upper(), "DATASET")
    print("=" * 50)

    print("Looking for:", path)

    if not path.exists():
        print("ERROR: File not found!")
        continue

    df = pd.read_csv(path)

    print("\nDataset shape:", df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head().to_string())

    print("\nMissing values:")
    print(df.isnull().sum().to_string())

    print("\nDuplicate rows:", df.duplicated().sum())

print("\nDataset inspection completed!")

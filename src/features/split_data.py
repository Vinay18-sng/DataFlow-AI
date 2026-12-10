
from pathlib import Path
import pandas as pd

BASE = Path(r"D:\DataFlow-AI")
GOLD = BASE / "data" / "gold"

df = pd.read_csv(
    GOLD / "forecast_features.csv",
    parse_dates=["timestamp", "target_timestamp"]
)

df = df.sort_values("target_timestamp").reset_index(drop=True)

# Chronological 70/15/15 split
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train = df.iloc[:train_end].copy()
val = df.iloc[train_end:val_end].copy()
test = df.iloc[val_end:].copy()

for name, part in [
    ("train", train),
    ("validation", val),
    ("test", test)
]:
    output = GOLD / f"{name}.csv"
    part.to_csv(output, index=False)
    print(
        name,
        len(part),
        part["target_timestamp"].min(),
        part["target_timestamp"].max()
    )

print("\nChronological splitting completed!")


from pathlib import Path
from collections import deque
import csv
import sqlite3

import numpy as np
import pandas as pd

BASE = Path(r"D:\DataFlow-AI")

DB_FILE = BASE / "data/streaming/electricity_events.db"
WEATHER_FILE = BASE / "data/silver/weather_clean.csv"
REFERENCE_FILE = BASE / "data/streaming/stream_features.csv"
OUTPUT_FILE = BASE / "data/streaming/incremental_features.csv"

TOPIC_PREFIX = "electricity-demand-full:"

FEATURES = [
    "hour", "day_of_week", "month", "is_weekend",
    "hour_sin", "hour_cos", "day_sin", "day_cos",
    "load_current", "load_lag_1", "load_lag_2",
    "load_lag_3", "load_lag_24", "load_lag_48",
    "load_lag_168", "rolling_mean_24",
    "rolling_std_24", "rolling_mean_168",
    "temperature_2m", "relative_humidity_2m",
    "precipitation", "wind_speed_10m", "cloud_cover"
]

WEATHER_COLUMNS = [
    "temperature_2m", "relative_humidity_2m",
    "precipitation", "wind_speed_10m", "cloud_cover"
]

print("\n========== INCREMENTAL FEATURE ENGINEERING ==========")

# 1. Load weather lookup by UTC timestamp
weather = pd.read_csv(WEATHER_FILE)
weather["timestamp"] = pd.to_datetime(
    weather["timestamp"], utc=True
)

if weather["timestamp"].duplicated().any():
    raise ValueError("Duplicate weather timestamps")

weather_lookup = (
    weather.set_index("timestamp")[WEATHER_COLUMNS]
    .to_dict(orient="index")
)

# 2. Keep only the last 169 hourly loads in memory
# Current hour + previous 168 hours
load_history = deque(maxlen=169)

previous_time = None
processed = 0
generated = 0

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# 3. Read the Kafka-consumed records in time order
with sqlite3.connect(DB_FILE) as db, open(
    OUTPUT_FILE, "w", newline="", encoding="utf-8"
) as output:

    writer = csv.DictWriter(
        output, fieldnames=["timestamp"] + FEATURES
    )
    writer.writeheader()

    cursor = db.execute(
        """
        SELECT timestamp, actual_load_mw
        FROM electricity_events
        WHERE substr(event_id, 1, ?) = ?
        ORDER BY timestamp
        """,
        (len(TOPIC_PREFIX), TOPIC_PREFIX)
    )

    for timestamp_text, actual_load in cursor:

        timestamp = pd.Timestamp(timestamp_text)

        if timestamp.tzinfo is None:
            raise ValueError("Missing timestamp timezone")

        timestamp = timestamp.tz_convert("UTC")

        # Verify hourly continuity
        if previous_time is not None:
            if timestamp - previous_time != pd.Timedelta(hours=1):
                raise ValueError(
                    f"Hourly gap detected at {timestamp}"
                )

        previous_time = timestamp
        processed += 1

        load = float(actual_load)

        if not np.isfinite(load) or load < 0:
            raise ValueError("Invalid electricity load")

        load_history.append(load)

        # Need current hour and 168 previous hours
        if len(load_history) < 169:
            continue

        if timestamp not in weather_lookup:
            raise ValueError(
                f"Weather unavailable for {timestamp}"
            )

        w = weather_lookup[timestamp]

        if not all(
            np.isfinite(float(w[col]))
            for col in WEATHER_COLUMNS
        ):
            raise ValueError("Invalid weather measurement")

        hour = timestamp.hour
        day = timestamp.dayofweek

        latest_24 = list(load_history)[-24:]
        latest_168 = list(load_history)[-168:]

        event_features = {
            "timestamp": timestamp.isoformat(),

            "hour": hour,
            "day_of_week": day,
            "month": timestamp.month,
            "is_weekend": int(day >= 5),

            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "day_sin": np.sin(2 * np.pi * day / 7),
            "day_cos": np.cos(2 * np.pi * day / 7),

            "load_current": load,
            "load_lag_1": load_history[-2],
            "load_lag_2": load_history[-3],
            "load_lag_3": load_history[-4],
            "load_lag_24": load_history[-25],
            "load_lag_48": load_history[-49],
            "load_lag_168": load_history[-169],

            "rolling_mean_24": float(
                np.mean(latest_24)
            ),
            "rolling_std_24": float(
                np.std(latest_24, ddof=1)
            ),
            "rolling_mean_168": float(
                np.mean(latest_168)
            ),
        }

        for col in WEATHER_COLUMNS:
            event_features[col] = float(w[col])

        writer.writerow(event_features)
        generated += 1

        if generated % 10000 == 0:
            print(
                f"Generated {generated:,} feature rows...",
                flush=True
            )

print("\n========== PROCESSING SUMMARY ==========")
print("Electricity events processed:", processed)
print("Feature rows generated:", generated)
print("Features per row:", len(FEATURES))

# 4. Compare against the verified batch-based features
incremental = pd.read_csv(OUTPUT_FILE)
reference = pd.read_csv(REFERENCE_FILE)

incremental["timestamp"] = pd.to_datetime(
    incremental["timestamp"], utc=True
)
reference["timestamp"] = pd.to_datetime(
    reference["timestamp"], utc=True
)

incremental = incremental.sort_values(
    "timestamp"
).reset_index(drop=True)

reference = reference.sort_values(
    "timestamp"
).reset_index(drop=True)

if not incremental["timestamp"].equals(
    reference["timestamp"]
):
    raise ValueError(
        "Incremental and reference timestamps differ"
    )

all_match = True

print("\n========== INCREMENTAL PARITY REPORT ==========")

for feature in FEATURES:
    a = incremental[feature].to_numpy(dtype=float)
    b = reference[feature].to_numpy(dtype=float)

    difference = float(np.max(np.abs(a - b)))

    matched = np.allclose(
        a, b, rtol=1e-8, atol=1e-6
    )

    if not matched:
        all_match = False

    print(
        f"{feature:24s} "
        f"{'PASS' if matched else 'MISMATCH':9s} "
        f"Max difference: {difference:.10f}"
    )

print("\n========== FINAL RESULT ==========")

if not all_match:
    raise RuntimeError(
        "Incremental features do not match batch features"
    )

print("Incremental feature parity: PASSED")
print("Output:", OUTPUT_FILE)
print("Incremental processing test completed!")

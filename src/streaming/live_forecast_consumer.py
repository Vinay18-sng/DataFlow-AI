
from pathlib import Path
from collections import deque
import json
import math
import sqlite3
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from confluent_kafka import Consumer, KafkaException

BASE = Path(r"D:\DataFlow-AI")

MODEL_FILE = BASE / "models/dataflow_random_forest_v1.joblib"
WEATHER_FILE = BASE / "data/silver/weather_clean.csv"
DB_FILE = BASE / "data/streaming/live_forecasts.db"

TOPIC = "electricity-demand-full"
GROUP_ID = "dataflow-live-forecast-v1"

# First experiment: 300 messages per execution
MAX_MESSAGES = 300
IDLE_TIMEOUT = 20

WEATHER_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "cloud_cover"
]

print("\n========== DATAFLOW AI LIVE CONSUMER ==========")

# 1. Use the compatible scikit-learn environment
if sklearn.__version__ != "1.6.1":
    raise RuntimeError(
        "Run with .venv-model (scikit-learn 1.6.1)"
    )

bundle = joblib.load(MODEL_FILE)
model = bundle["model"]
features = list(bundle["features"])

if features != list(model.feature_names_in_):
    raise ValueError("Model feature schema mismatch")

print("Model:", type(model).__name__)
print("Features:", len(features))

# 2. Load historical weather lookup
weather = pd.read_csv(WEATHER_FILE)

weather["timestamp"] = pd.to_datetime(
    weather["timestamp"], utc=True
)

if weather["timestamp"].duplicated().any():
    raise ValueError("Duplicate weather timestamps")

weather_lookup = weather.set_index("timestamp")[
    WEATHER_COLUMNS
].to_dict(orient="index")

# 3. SQLite stores readings and forecasts durably
DB_FILE.parent.mkdir(parents=True, exist_ok=True)
db = sqlite3.connect(DB_FILE)

db.execute("""
CREATE TABLE IF NOT EXISTS readings (
    topic TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    actual_load_mw REAL NOT NULL,
    kafka_partition INTEGER NOT NULL,
    kafka_offset INTEGER NOT NULL,
    PRIMARY KEY (topic, timestamp)
)
""")

db.execute("""
CREATE TABLE IF NOT EXISTS forecasts (
    topic TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    target_timestamp TEXT NOT NULL,
    predicted_next_hour_mw REAL NOT NULL,
    current_load_mw REAL NOT NULL,
    kafka_partition INTEGER NOT NULL,
    kafka_offset INTEGER NOT NULL,
    PRIMARY KEY (topic, timestamp)
)
""")

db.commit()

# 4. Recover the last 169 readings from SQLite
history = deque(maxlen=169)

saved_rows = db.execute(
    """
    SELECT timestamp, actual_load_mw
    FROM readings
    WHERE topic = ?
    ORDER BY timestamp DESC
    LIMIT 169
    """,
    (TOPIC,)
).fetchall()

for timestamp_text, load in reversed(saved_rows):
    timestamp = pd.Timestamp(timestamp_text).tz_convert("UTC")
    history.append((timestamp, float(load)))

print("Recovered historical readings:", len(history))

# 5. Construct a feature row from the rolling state
def build_features(timestamp, loads):
    hour = timestamp.hour
    day = timestamp.dayofweek

    values = np.asarray(loads, dtype=float)

    recent_24 = values[-24:]
    recent_168 = values[-168:]

    w = weather_lookup.get(timestamp)

    if w is None:
        raise ValueError(
            f"Historical weather missing: {timestamp}"
        )

    row = {
        "hour": hour,
        "day_of_week": day,
        "month": timestamp.month,
        "is_weekend": int(day >= 5),

        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "day_sin": np.sin(2 * np.pi * day / 7),
        "day_cos": np.cos(2 * np.pi * day / 7),

        "load_current": values[-1],

        "load_lag_1": values[-2],
        "load_lag_2": values[-3],
        "load_lag_3": values[-4],
        "load_lag_24": values[-25],
        "load_lag_48": values[-49],
        "load_lag_168": values[-169],

        "rolling_mean_24": np.mean(recent_24),
        "rolling_std_24": np.std(recent_24, ddof=1),
        "rolling_mean_168": np.mean(recent_168),
    }

    for column in WEATHER_COLUMNS:
        row[column] = float(w[column])

    X = pd.DataFrame([row], columns=features)

    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid feature values")

    return X

# 6. Subscribe to Kafka with persistent offsets

consumer = Consumer({
    "bootstrap.servers": "127.0.0.1:9092",
    "broker.address.family": "v4",
    "group.id": GROUP_ID,
    "auto.offset.reset": "earliest",
    "enable.auto.commit": False,
    "enable.auto.offset.store": False
})

consumer.subscribe([TOPIC])

processed = 0
predicted = 0
duplicates = 0
last_message_time = time.monotonic()

print("Listening for Kafka events...", flush=True)

try:
    while processed < MAX_MESSAGES:

        message = consumer.poll(1.0)

        if message is None:
            if time.monotonic() - last_message_time > IDLE_TIMEOUT:
                print("No new events within idle timeout.")
                break
            continue

        if message.error():
            raise KafkaException(message.error())

        last_message_time = time.monotonic()

        event = json.loads(
            message.value().decode("utf-8")
        )

        timestamp = pd.to_datetime(
            event["timestamp"], utc=True
        )

        load = float(event["actual_load_mw"])

        if not math.isfinite(load) or load < 0:
            raise ValueError("Invalid electricity reading")

        timestamp_text = timestamp.isoformat()

        # 7. Check whether the event was already stored
        existing = db.execute(
            """
            SELECT actual_load_mw
            FROM readings
            WHERE topic = ? AND timestamp = ?
            """,
            (TOPIC, timestamp_text)
        ).fetchone()

        if existing is not None:
            if not np.isclose(
                existing[0], load, rtol=0, atol=1e-6
            ):
                raise ValueError(
                    "Conflicting values for the same timestamp"
                )

            duplicates += 1

            consumer.commit(
                message=message,
                asynchronous=False
            )

            processed += 1
            continue

        # 8. Check chronological continuity
        if history:
            previous_time = history[-1][0]

            if timestamp - previous_time != pd.Timedelta(hours=1):
                raise ValueError(
                    f"Out-of-order or missing hour: {timestamp}"
                )

        candidate = list(history)
        candidate.append((timestamp, load))
        candidate = candidate[-169:]

        prediction = None
        target_timestamp = None

        # Warm-up requires 169 observations
        if len(candidate) == 169:

            loads = [value for _, value in candidate]

            X = build_features(timestamp, loads)

            prediction = float(model.predict(X)[0])

            target_timestamp = timestamp + pd.Timedelta(
                hours=1
            )

        # 9. Write reading and forecast together
        # in a single SQLite transaction
        with db:
            db.execute(
                """
                INSERT INTO readings
                (
                    topic, timestamp, actual_load_mw,
                    kafka_partition, kafka_offset
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    TOPIC,
                    timestamp_text,
                    load,
                    message.partition(),
                    message.offset()
                )
            )

            if prediction is not None:
                db.execute(
                    """
                    INSERT INTO forecasts
                    (
                        topic, timestamp, target_timestamp,
                        predicted_next_hour_mw, current_load_mw,
                        kafka_partition, kafka_offset
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        TOPIC,
                        timestamp_text,
                        target_timestamp.isoformat(),
                        prediction,
                        load,
                        message.partition(),
                        message.offset()
                    )
                )

        # 10. Update in-memory state after SQLite succeeds
        history.append((timestamp, load))

        # 11. Commit Kafka only after the database commit
        consumer.commit(
            message=message,
            asynchronous=False
        )

        processed += 1

        if prediction is not None:
            predicted += 1

        if processed % 50 == 0:
            print(
                f"Processed: {processed} | "
                f"New forecasts: {predicted} | "
                f"Last load: {load:.2f} MW",
                flush=True
            )

finally:
    consumer.close()
    db.close()

print("\n========== LIVE FORECAST SUMMARY ==========")
print("Messages processed:", processed)
print("New forecasts generated:", predicted)
print("Duplicate messages skipped:", duplicates)
print("Database:", DB_FILE)
print("Consumer batch completed!")

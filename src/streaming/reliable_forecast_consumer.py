
from pathlib import Path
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

TOPIC = "dataflow-reliability-test-v1"
GROUP_ID = "dataflow-reliability-consumer-v1"

DB_FILE = BASE / "data/streaming/reliability_test.db"
MODEL_FILE = BASE / "models/dataflow_random_forest_v1.joblib"
WEATHER_FILE = BASE / "data/silver/weather_clean.csv"

MAX_MESSAGES = 501

WEATHER_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "cloud_cover"
]

if sklearn.__version__ != "1.6.1":
    raise RuntimeError("Use .venv-model with scikit-learn 1.6.1")

bundle = joblib.load(MODEL_FILE)
model = bundle["model"]
features = list(bundle["features"])

if features != list(model.feature_names_in_):
    raise ValueError("Model feature schema mismatch")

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

DB_FILE.parent.mkdir(parents=True, exist_ok=True)
db = sqlite3.connect(DB_FILE)

db.executescript("""
CREATE TABLE IF NOT EXISTS processed_events (
    topic TEXT NOT NULL,
    partition_id INTEGER NOT NULL,
    kafka_offset INTEGER NOT NULL,
    event_timestamp TEXT,
    status TEXT NOT NULL,
    details TEXT,
    PRIMARY KEY (topic, partition_id, kafka_offset)
);

CREATE TABLE IF NOT EXISTS readings (
    timestamp TEXT PRIMARY KEY,
    actual_load_mw REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS forecasts (
    timestamp TEXT PRIMARY KEY,
    target_timestamp TEXT NOT NULL,
    predicted_next_hour_mw REAL NOT NULL
);
""")
db.commit()

# Recover a contiguous suffix of up to 169 readings.
saved = db.execute(
    """
    SELECT timestamp, actual_load_mw
    FROM readings
    ORDER BY timestamp DESC
    LIMIT 169
    """
).fetchall()

history = []

for text, value in reversed(saved):
    ts = pd.Timestamp(text).tz_convert("UTC")

    if history and (
        ts - history[-1][0] != pd.Timedelta(hours=1)
    ):
        history.clear()

    history.append((ts, float(value)))

last_timestamp = history[-1][0] if history else None

print("\n========== RELIABLE KAFKA CONSUMER ==========")
print("Recovered contiguous readings:", len(history))


def predict_from_history(candidate):
    timestamp = candidate[-1][0]

    w = weather_lookup.get(timestamp)

    if w is None:
        return None

    if not all(
        math.isfinite(float(w[col]))
        for col in WEATHER_COLUMNS
    ):
        return None

    values = np.array(
        [load for _, load in candidate], dtype=float
    )

    hour = timestamp.hour
    day = timestamp.dayofweek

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
        "rolling_mean_24": np.mean(values[-24:]),
        "rolling_std_24": np.std(values[-24:], ddof=1),
        "rolling_mean_168": np.mean(values[-168:])
    }

    for col in WEATHER_COLUMNS:
        row[col] = float(w[col])

    X = pd.DataFrame([row], columns=features)

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite model feature")

    return float(model.predict(X)[0])


consumer = Consumer({
    "bootstrap.servers": "127.0.0.1:9092",
    "broker.address.family": "v4",
    "group.id": GROUP_ID,
    "auto.offset.reset": "earliest",
    "enable.auto.commit": False,
    "enable.auto.offset.store": False
})

consumer.subscribe([TOPIC])

counts = {}
scanned = 0
idle_since = time.monotonic()

try:
    while scanned < MAX_MESSAGES:
        msg = consumer.poll(1.0)

        if msg is None:
            if time.monotonic() - idle_since > 15:
                print("No more messages in this batch.")
                break
            continue

        if msg.error():
            raise KafkaException(msg.error())

        idle_since = time.monotonic()

        # Offsets recorded previously can be safely replayed.
        already_processed = db.execute(
            """
            SELECT 1 FROM processed_events
            WHERE topic = ?
              AND partition_id = ?
              AND kafka_offset = ?
            """,
            (TOPIC, msg.partition(), msg.offset())
        ).fetchone()

        if already_processed:
            consumer.commit(
                message=msg, asynchronous=False
            )
            scanned += 1
            counts["REPLAYED_OFFSET"] = (
                counts.get("REPLAYED_OFFSET", 0) + 1
            )
            continue

        status = "WARMUP"
        details = ""
        timestamp = None
        new_reading = False
        candidate = None
        prediction = None

        try:
            event = json.loads(
                msg.value().decode("utf-8")
            )

            timestamp = pd.to_datetime(
                event["timestamp"], utc=True
            )

            load = float(event["actual_load_mw"])

            if not math.isfinite(load) or load < 0:
                raise ValueError("Invalid load")

        except (ValueError, KeyError, TypeError) as error:
            status = "BAD_EVENT"
            details = str(error)

        else:
            text = timestamp.isoformat()

            existing = db.execute(
                """
                SELECT actual_load_mw
                FROM readings
                WHERE timestamp = ?
                """,
                (text,)
            ).fetchone()

            if existing:
                status = "DUPLICATE"
                if not np.isclose(
                    existing[0], load, rtol=0, atol=1e-6
                ):
                    status = "CONFLICT"
                    details = "Same hour, different load"

            elif (
                last_timestamp is not None
                and timestamp <= last_timestamp
            ):
                status = "LATE_EVENT"
                details = "Older than latest accepted hour"

            else:
                gap = (
                    last_timestamp is not None
                    and timestamp - last_timestamp
                    != pd.Timedelta(hours=1)
                )

                candidate = (
                    [(timestamp, load)]
                    if gap
                    else (history + [(timestamp, load)])[-169:]
                )

                new_reading = True

                if gap:
                    status = "GAP"
                    details = "Rolling history reset"

                if len(candidate) == 169:
                    if event.get("simulate_weather_missing"):
                        status = "WEATHER_MISSING"
                        details = "Injected missing weather"
                    else:
                        prediction = predict_from_history(
                            candidate
                        )

                        if prediction is None:
                            status = "WEATHER_MISSING"
                            details = "Archived weather unavailable"
                        else:
                            status = "FORECAST"

        # All database changes for this event are atomic.
        with db:
            if new_reading:
                db.execute(
                    """
                    INSERT INTO readings
                    (timestamp, actual_load_mw)
                    VALUES (?, ?)
                    """,
                    (timestamp.isoformat(), load)
                )

            if prediction is not None:
                db.execute(
                    """
                    INSERT INTO forecasts
                    (
                        timestamp,
                        target_timestamp,
                        predicted_next_hour_mw
                    )
                    VALUES (?, ?, ?)
                    """,
                    (
                        timestamp.isoformat(),
                        (
                            timestamp + pd.Timedelta(hours=1)
                        ).isoformat(),
                        prediction
                    )
                )

            db.execute(
                """
                INSERT INTO processed_events
                (
                    topic, partition_id, kafka_offset,
                    event_timestamp, status, details
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    TOPIC,
                    msg.partition(),
                    msg.offset(),
                    timestamp.isoformat()
                    if timestamp is not None else None,
                    status,
                    details
                )
            )

        # Update memory only after successful SQLite commit.
        if new_reading:
            history = candidate
            last_timestamp = timestamp

        # Acknowledgement follows durable processing.
        consumer.commit(
            message=msg, asynchronous=False
        )

        scanned += 1
        counts[status] = counts.get(status, 0) + 1

        if scanned % 100 == 0:
            print(f"Processed {scanned} messages")

finally:
    consumer.close()
    db.close()

print("\n========== RELIABILITY SUMMARY ==========")
print("Messages handled:", scanned)

for status, number in sorted(counts.items()):
    print(f"{status}: {number}")

print("Database:", DB_FILE)

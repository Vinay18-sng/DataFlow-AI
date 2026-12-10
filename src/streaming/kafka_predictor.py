
from pathlib import Path
import json
import sqlite3
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from confluent_kafka import Consumer, KafkaException

BASE = Path(r"D:\DataFlow-AI")

MODEL_PATH = BASE / "models" / "dataflow_random_forest_v1.joblib"
GOLD_PATH = BASE / "data" / "gold" / "test.csv"
DB_PATH = BASE / "data" / "streaming" / "stream_forecasts.db"

TOPIC = "electricity-demand-full"
GROUP_ID = "dataflow-ml-prediction-v1"
MAX_PREDICTIONS = 100

if sklearn.__version__ != "1.6.1":
    raise RuntimeError("Use .venv-model with scikit-learn 1.6.1")

# 1. Load model and feature schema
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
features = list(bundle["features"])

if features != list(model.feature_names_in_):
    raise ValueError("Feature order does not match the model")

print("Model loaded:", type(model).__name__)
print("Feature count:", len(features))

# 2. Load historical Gold test features
gold = pd.read_csv(GOLD_PATH)

gold["timestamp"] = pd.to_datetime(
    gold["timestamp"], utc=True
)
gold["target_timestamp"] = pd.to_datetime(
    gold["target_timestamp"], utc=True
)

if gold["timestamp"].duplicated().any():
    raise ValueError("Duplicate timestamps in Gold test data")

gold = gold.set_index("timestamp", drop=False)

# 3. Prepare prediction storage
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

db = sqlite3.connect(DB_PATH)

db.execute("""
CREATE TABLE IF NOT EXISTS forecasts (
    source_topic TEXT NOT NULL,
    event_timestamp TEXT NOT NULL,
    target_timestamp TEXT NOT NULL,
    current_load_mw REAL NOT NULL,
    actual_next_hour_mw REAL NOT NULL,
    predicted_next_hour_mw REAL NOT NULL,
    absolute_error_mw REAL NOT NULL,
    kafka_offset INTEGER NOT NULL,
    PRIMARY KEY(source_topic, event_timestamp)
)
""")
db.commit()

# 4. Kafka consumer with manual commits
consumer = Consumer({
    "bootstrap.servers": "localhost:9092",
    "group.id": GROUP_ID,
    "auto.offset.reset": "earliest",
    "enable.auto.commit": False,
    "enable.auto.offset.store": False
})

consumer.subscribe([TOPIC])

predicted = 0
scanned = 0
duplicates = 0
last_message_time = time.monotonic()

print("\nListening to Kafka for historical predictions...")

try:
    while predicted < MAX_PREDICTIONS:

        message = consumer.poll(1.0)

        if message is None:
            if time.monotonic() - last_message_time > 20:
                print("No more messages available.")
                break
            continue

        if message.error():
            raise KafkaException(message.error())

        last_message_time = time.monotonic()
        scanned += 1

        event = json.loads(
            message.value().decode("utf-8")
        )

        event_time = pd.to_datetime(
            event["timestamp"], utc=True
        )

        # 5. Only forecast observations in the test period
        if event_time not in gold.index:
            if scanned % 500 == 0:
                consumer.commit(
                    message=message,
                    asynchronous=False
                )
            continue

        row = gold.loc[event_time]

        actual_current = float(event["actual_load_mw"])
        expected_current = float(row["load_current"])

        if not np.isclose(
            actual_current,
            expected_current,
            atol=1e-6,
            rtol=0
        ):
            raise ValueError(
                f"Load mismatch at {event_time}"
            )

        # 6. Prepare the model's 23 input features
        X = pd.DataFrame(
            [row[features].to_dict()],
            columns=features
        )

        if not np.isfinite(
            X.to_numpy(dtype=float)
        ).all():
            raise ValueError("Invalid model feature values")

        # 7. Predict next-hour demand
        prediction = float(model.predict(X)[0])
        actual_next = float(row["target_next_hour"])
        error = abs(actual_next - prediction)

        # 8. Store prediction before committing Kafka offset
        with db:
            cursor = db.execute("""
                INSERT OR IGNORE INTO forecasts (
                    source_topic,
                    event_timestamp,
                    target_timestamp,
                    current_load_mw,
                    actual_next_hour_mw,
                    predicted_next_hour_mw,
                    absolute_error_mw,
                    kafka_offset
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                TOPIC,
                event_time.isoformat(),
                row["target_timestamp"].isoformat(),
                actual_current,
                actual_next,
                prediction,
                error,
                message.offset()
            ))

        if cursor.rowcount == 1:
            predicted += 1
        else:
            duplicates += 1

        consumer.commit(
            message=message,
            asynchronous=False
        )

        if predicted > 0 and predicted % 10 == 0:
            print(
                f"Predictions: {predicted} | "
                f"Latest forecast: {prediction:.2f} MW",
                flush=True
            )

finally:
    consumer.close()
    db.close()

print("\n========== KAFKA ML SUMMARY ==========")
print("Kafka messages scanned:", scanned)
print("New predictions:", predicted)
print("Duplicate predictions:", duplicates)
print("Database:", DB_PATH)
print("Kafka ML prediction test completed!")

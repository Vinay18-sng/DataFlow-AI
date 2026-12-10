
from pathlib import Path
from datetime import datetime
import json
import math
import sqlite3
import time

from confluent_kafka import Consumer, KafkaException

BASE_DIR = Path(r"D:\DataFlow-AI")
DB_PATH = BASE_DIR / "data" / "streaming" / "electricity_events.db"

TOPIC = "electricity-demand-full"
GROUP_ID = "dataflow-full-replay-v1"
MAX_MESSAGES = 100000
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# 1. Create persistent SQLite storage
db = sqlite3.connect(DB_PATH)

db.execute("""
CREATE TABLE IF NOT EXISTS electricity_events (
    event_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    actual_load_mw REAL NOT NULL,
    forecast_load_mw REAL NOT NULL,
    kafka_partition INTEGER NOT NULL,
    kafka_offset INTEGER NOT NULL
)
""")
db.commit()

# 2. Create Kafka consumer
consumer = Consumer({
    "bootstrap.servers": "localhost:9092",
    "group.id": GROUP_ID,
    "auto.offset.reset": "earliest",
    "enable.auto.commit": False,
    "enable.auto.offset.store": False
})

consumer.subscribe([TOPIC])

processed = 0
inserted = 0
duplicates = 0
last_message_time = time.monotonic()

print("Starting durable Kafka consumer...", flush=True)

try:
    while processed < MAX_MESSAGES:

        message = consumer.poll(1.0)

        if message is None:
            if time.monotonic() - last_message_time > 12:
                print("No new messages. Ending batch.")
                break
            continue

        if message.error():
            raise KafkaException(message.error())

        last_message_time = time.monotonic()

        # 3. Decode event
        event = json.loads(
            message.value().decode("utf-8")
        )

        required = [
            "timestamp",
            "actual_load_mw",
            "forecast_load_mw"
        ]

        if any(k not in event for k in required):
            raise ValueError("Missing event fields")

        timestamp = datetime.fromisoformat(
            event["timestamp"].replace("Z", "+00:00")
        )

        if timestamp.tzinfo is None:
            raise ValueError("Timestamp must have a timezone")

        actual = float(event["actual_load_mw"])
        forecast = float(event["forecast_load_mw"])

        if not all(
            math.isfinite(x) and x >= 0
            for x in (actual, forecast)
        ):
            raise ValueError("Invalid electricity load")

        # One observation per timestamp for this topic
        timestamp_text = timestamp.isoformat()
        event_id = f"{TOPIC}:{timestamp_text}"

        # 4. Save before committing Kafka offset
        with db:
            cursor = db.execute("""
                INSERT OR IGNORE INTO electricity_events
                (
                    event_id, timestamp,
                    actual_load_mw, forecast_load_mw,
                    kafka_partition, kafka_offset
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                event_id,
                timestamp_text,
                actual,
                forecast,
                message.partition(),
                message.offset()
            ))

            was_inserted = cursor.rowcount == 1

        # 5. Commit only after database transaction
        consumer.commit(
            message=message,
            asynchronous=False
        )

        processed += 1

        if was_inserted:
            inserted += 1
        else:
            duplicates += 1

        print(
            f"Processed {processed} | "
            f"New: {inserted} | "
            f"Duplicates: {duplicates}",
            flush=True
        )

finally:
    consumer.close()
    db.close()

print("\n========== DURABLE CONSUMER SUMMARY ==========")
print("Messages processed:", processed)
print("New records inserted:", inserted)
print("Duplicates skipped:", duplicates)
print("Database:", DB_PATH)

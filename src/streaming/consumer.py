
from pathlib import Path
from datetime import datetime
import csv
import json
import time
import uuid

from confluent_kafka import Consumer, KafkaException

BASE_DIR = Path(r"D:\DataFlow-AI")
OUTPUT_DIR = BASE_DIR / "data" / "streaming"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "electricity_events_100.csv"

TOPIC = "electricity-demand-test-100"
MAX_RECORDS = 100

consumer = Consumer({
    "bootstrap.servers": "localhost:9092",
    "group.id": f"dataflow-test-{uuid.uuid4().hex[:8]}",
    "auto.offset.reset": "earliest",
    "enable.auto.commit": False
})

fields = [
    "event_type",
    "timestamp",
    "actual_load_mw",
    "forecast_load_mw"
]

consumer.subscribe([TOPIC])

count = 0
deadline = time.monotonic() + 60

print("Listening for Kafka events...", flush=True)

try:
    with open(
        OUTPUT_FILE, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        while count < MAX_RECORDS:
            if time.monotonic() >= deadline:
                print("Stopped: no more events within timeout.")
                break

            message = consumer.poll(1.0)

            if message is None:
                continue

            if message.error():
                raise KafkaException(message.error())

            event = json.loads(
                message.value().decode("utf-8")
            )

            if any(field not in event for field in fields):
                raise ValueError("Event has missing fields")

            datetime.fromisoformat(event["timestamp"])
            actual = float(event["actual_load_mw"])
            forecast = float(event["forecast_load_mw"])

            if not (actual >= 0 and forecast >= 0):
                raise ValueError("Negative electricity load")

            writer.writerow({
                "event_type": event["event_type"],
                "timestamp": event["timestamp"],
                "actual_load_mw": actual,
                "forecast_load_mw": forecast
            })

            file.flush()
            consumer.commit(message=message, asynchronous=False)

            count += 1
            print(
                f"Received {count}: "
                f"{event['timestamp']} | {actual:.2f} MW",
                flush=True
            )

finally:
    consumer.close()

print("\n========== CONSUMER SUMMARY ==========")
print("Records processed:", count)
print("Saved to:", OUTPUT_FILE)

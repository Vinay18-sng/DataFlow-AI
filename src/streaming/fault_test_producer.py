
from pathlib import Path
import json
import sqlite3

import pandas as pd
from confluent_kafka import Producer

BASE = Path(r"D:\DataFlow-AI")
SOURCE_DB = BASE / "data/streaming/electricity_events.db"

TOPIC = "dataflow-reliability-test-v1"
SOURCE_TOPIC = "electricity-demand-full:"

with sqlite3.connect(SOURCE_DB) as db:
    rows = db.execute(
        """
        SELECT timestamp, actual_load_mw
        FROM electricity_events
        WHERE substr(event_id, 1, ?) = ?
        ORDER BY timestamp
        LIMIT 500
        """,
        (len(SOURCE_TOPIC), SOURCE_TOPIC)
    ).fetchall()

if len(rows) != 500:
    raise ValueError("Need 500 source observations")

timestamps = pd.to_datetime(
    [row[0] for row in rows], utc=True
)

if not all(
    timestamps[i] - timestamps[i - 1]
    == pd.Timedelta(hours=1)
    for i in range(1, len(timestamps))
):
    raise ValueError("Source hours must be contiguous")

producer = Producer({
    "bootstrap.servers": "127.0.0.1:9092",
    "client.id": "dataflow-fault-test"
})

delivered = 0
failed = 0

def delivery_report(error, message):
    global delivered, failed

    if error:
        failed += 1
        print("Delivery failed:", error)
    else:
        delivered += 1

def send(index, missing_weather=False):
    timestamp, load = rows[index]

    event = {
        "timestamp": pd.Timestamp(timestamp).isoformat(),
        "actual_load_mw": float(load),
        # A deliberate test-only fault injection:
        "simulate_weather_missing": missing_weather
    }

    producer.produce(
        TOPIC,
        key=event["timestamp"].encode("utf-8"),
        value=json.dumps(event).encode("utf-8"),
        callback=delivery_report
    )

    producer.poll(0)

print("Publishing controlled reliability test events...")

for i in range(500):
    # Deliberately omit hour 250 at its normal position.
    if i == 250:
        continue

    send(i, missing_weather=(i == 440))

    # Deliberate duplicate
    if i == 180:
        send(180)

    # Delayed reading: publish hour 250 after hour 260
    if i == 260:
        send(250)

remaining = producer.flush(30)

print("\n========== FAULT PRODUCER SUMMARY ==========")
print("Messages delivered:", delivered)
print("Delivery failures:", failed)
print("Pending:", remaining)
print("Injected: duplicate, gap, late event, missing weather")

if failed or remaining or delivered != 501:
    raise RuntimeError("Fault-test publishing incomplete")

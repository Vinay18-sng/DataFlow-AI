
from pathlib import Path
import json
import time

import pandas as pd
from confluent_kafka import Producer

BASE_DIR = Path(r"D:\DataFlow-AI")
DATA_FILE = BASE_DIR / "data" / "silver" / "electricity_clean.csv"

TOPIC = "electricity-demand-full"
MAX_RECORDS = 100000

producer = Producer({
    "bootstrap.servers": "localhost:9092",
    "client.id": "dataflow-historical-replay"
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
        print(
            f"Delivered: partition={message.partition()} "
            f"offset={message.offset()}"
        )

columns = [
    "timestamp",
    "AT_load_actual_entsoe_transparency",
    "AT_load_forecast_entsoe_transparency"
]

df = pd.read_csv(DATA_FILE, usecols=columns)
df = df.dropna(subset=columns).head(MAX_RECORDS)

print("Starting historical replay...")

for _, row in df.iterrows():
    event = {
        "event_type": "electricity_load",
        "timestamp": str(row["timestamp"]),
        "actual_load_mw": float(
            row["AT_load_actual_entsoe_transparency"]
        ),
        "forecast_load_mw": float(
            row["AT_load_forecast_entsoe_transparency"]
        )
    }

    producer.produce(
        TOPIC,
        key=event["timestamp"].encode("utf-8"),
        value=json.dumps(event).encode("utf-8"),
        callback=delivery_report
    )

    producer.poll(0)


remaining = producer.flush(15)

print("\n========== PRODUCER SUMMARY ==========")
print("Records attempted:", len(df))
print("Delivered:", delivered)
print("Failed:", failed)
print("Still pending:", remaining)

if failed or remaining or delivered != len(df):
    raise RuntimeError("Not all Kafka messages were delivered")

print("Historical replay completed!")

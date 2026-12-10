"""DataFlow AI Phase 25: isolated, reliable historical Kafka forecast consumer.

Install: python -m pip install confluent-kafka
Run:     python src/streaming/reliable_live_consumer_v2.py
Requires the previously populated dataflow-reliability-test-v1 Kafka topic.
This is a historical simulation; archived weather publication time is not known.
"""
from collections import Counter, deque
from contextlib import closing
from pathlib import Path
import json
import math
import sqlite3
import time

from confluent_kafka import Consumer, KafkaException
import joblib
import numpy as np
import pandas as pd
import sklearn

BASE = Path(r"D:\DataFlow-AI")
TOPIC = "dataflow-reliability-test-v1"
GROUP = "dataflow-reliable-v2-demo-v1"
DB_FILE = BASE / "data/streaming/reliable_live_v2.db"
MODEL_FILE = BASE / "models/dataflow_random_forest_v1.joblib"
WEATHER_FILE = BASE / "data/silver/weather_clean.csv"
MAX_EVENTS = 501
WEATHER_COLS = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m", "cloud_cover"]

if sklearn.__version__ != "1.6.1":
    raise RuntimeError("Use .venv-model with scikit-learn==1.6.1")

bundle = joblib.load(MODEL_FILE)
model = bundle["model"]
features = list(bundle["features"])
if len(features) != 23 or features != list(model.feature_names_in_):
    raise RuntimeError("Incorrect model feature schema")

weather = pd.read_csv(WEATHER_FILE)
weather["timestamp"] = pd.to_datetime(weather["timestamp"], utc=True)
if weather["timestamp"].duplicated().any():
    raise ValueError("Duplicate weather timestamps")
weather_lookup = weather.set_index("timestamp")[WEATHER_COLS].to_dict("index")

DB_FILE.parent.mkdir(parents=True, exist_ok=True)


def load_state(db):
    """Reconstruct a contiguous suffix, ordered by event time, after restart."""
    rows = db.execute("SELECT timestamp, load_mw FROM readings ORDER BY timestamp DESC LIMIT 169").fetchall()
    suffix = deque(maxlen=169)
    for ts_text, value in reversed(rows):
        ts = pd.Timestamp(ts_text).tz_convert("UTC")
        if suffix and ts - suffix[-1][0] != pd.Timedelta(hours=1):
            suffix.clear()
        suffix.append((ts, float(value)))
    return suffix


def make_features(history, w):
    ts = history[-1][0]
    x = np.array([load for _, load in history], dtype=float)
    hour, day = ts.hour, ts.dayofweek
    row = {
        "hour": hour, "day_of_week": day, "month": ts.month,
        "is_weekend": int(day >= 5),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "day_sin": np.sin(2 * np.pi * day / 7),
        "day_cos": np.cos(2 * np.pi * day / 7),
        "load_current": x[-1], "load_lag_1": x[-2], "load_lag_2": x[-3],
        "load_lag_3": x[-4], "load_lag_24": x[-25],
        "load_lag_48": x[-49], "load_lag_168": x[-169],
        "rolling_mean_24": np.mean(x[-24:]),
        "rolling_std_24": np.std(x[-24:], ddof=1),
        "rolling_mean_168": np.mean(x[-168:]),
    }
    row.update({k: float(w[k]) for k in WEATHER_COLS})
    result = pd.DataFrame([row], columns=features)
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite feature value")
    return result


with closing(sqlite3.connect(DB_FILE)) as db:
    db.executescript("""
    CREATE TABLE IF NOT EXISTS readings (
        timestamp TEXT PRIMARY KEY, load_mw REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS forecasts (
        timestamp TEXT PRIMARY KEY, target_timestamp TEXT NOT NULL,
        predicted_next_hour_mw REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS event_log (
        topic TEXT NOT NULL, partition_id INTEGER NOT NULL, kafka_offset INTEGER NOT NULL,
        timestamp TEXT, status TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '',
        PRIMARY KEY(topic, partition_id, kafka_offset)
    );
    """)
    db.commit()
    history = load_state(db)
    latest = history[-1][0] if history else None
    print(f"Recovered {len(history)} contiguous readings")

    consumer = Consumer({
        "bootstrap.servers": "127.0.0.1:9092",
        "broker.address.family": "v4",
        "group.id": GROUP,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
        "enable.auto.offset.store": False,
    })
    consumer.subscribe([TOPIC])
    counters = Counter()
    handled = 0
    idle_start = time.monotonic()

    try:
        while handled < MAX_EVENTS:
            msg = consumer.poll(1)
            if msg is None:
                if time.monotonic() - idle_start > 15:
                    break
                continue
            if msg.error():
                raise KafkaException(msg.error())
            idle_start = time.monotonic()
            identity = (msg.topic(), msg.partition(), msg.offset())
            if db.execute(
                "SELECT 1 FROM event_log WHERE topic=? AND partition_id=? AND kafka_offset=?",
                identity,
            ).fetchone():
                consumer.commit(message=msg, asynchronous=False)
                counters["REPLAYED_OFFSET"] += 1
                handled += 1
                continue

            status, detail, ts, load, candidate, prediction = "BAD_EVENT", "", None, None, None, None
            try:
                event = json.loads(msg.value().decode("utf-8"))
                ts = pd.to_datetime(event["timestamp"], utc=True, errors="raise")
                if pd.isna(ts):
                    raise ValueError("Invalid timestamp")
                load = float(event["actual_load_mw"])
                if not math.isfinite(load) or load < 0:
                    raise ValueError("Invalid electricity load")
                ts_text = ts.isoformat()
                original = db.execute("SELECT load_mw FROM readings WHERE timestamp=?", (ts_text,)).fetchone()
                if original is not None:
                    status = "DUPLICATE" if math.isclose(original[0], load, rel_tol=0, abs_tol=1e-6) else "CONFLICT"
                elif latest is not None and ts <= latest:
                    status = "LATE_EVENT"
                else:
                    gap = latest is not None and ts - latest != pd.Timedelta(hours=1)
                    candidate = deque([(ts, load)] if gap else list(history) + [(ts, load)], maxlen=169)
                    if gap:
                        status, detail = "GAP", "Missing hour; rolling state reset"
                    elif len(candidate) < 169:
                        status = "WARMUP"
                    else:
                        w = weather_lookup.get(ts)
                        if (event.get("simulate_weather_missing", False)
                            or w is None
                            or any(not math.isfinite(float(w[k])) for k in WEATHER_COLS)):
                            status = "WEATHER_MISSING"
                        else:
                            prediction = float(model.predict(make_features(candidate, w))[0])
                            status = "FORECAST"
            except (ValueError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as error:
                status, detail = "BAD_EVENT", str(error)

            # One SQLite transaction: source event, forecast, and audit log.
            with db:
                if candidate is not None:
                    db.execute("INSERT INTO readings(timestamp,load_mw) VALUES(?,?)", (ts.isoformat(), load))
                if prediction is not None:
                    db.execute(
                        "INSERT INTO forecasts(timestamp,target_timestamp,predicted_next_hour_mw) VALUES(?,?,?)",
                        (ts.isoformat(), (ts + pd.Timedelta(hours=1)).isoformat(), prediction),
                    )
                db.execute(
                    "INSERT INTO event_log(topic,partition_id,kafka_offset,timestamp,status,detail) VALUES(?,?,?,?,?,?)",
                    (*identity, ts.isoformat() if ts is not None else None, status, detail),
                )

            if candidate is not None:
                history = candidate
                latest = ts
            # Only acknowledge after durable successful commit.
            consumer.commit(message=msg, asynchronous=False)
            counters[status] += 1
            handled += 1
            if handled % 100 == 0:
                print(f"Handled {handled} messages")
    finally:
        consumer.close()

    print("\n========== RELIABLE LIVE V2 SUMMARY ==========")
    print("Messages handled:", handled)
    for status, count in sorted(counters.items()):
        print(f"{status}: {count}")
    print("Stored readings:", db.execute("SELECT COUNT(*) FROM readings").fetchone()[0])
    print("Stored forecasts:", db.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0])
    print("Audited events:", db.execute("SELECT COUNT(*) FROM event_log").fetchone()[0])
    print("Database:", DB_FILE)

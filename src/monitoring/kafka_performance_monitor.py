
from pathlib import Path
from contextlib import closing
from datetime import datetime, timezone
import json
import sqlite3
import subprocess

import numpy as np
import pandas as pd

BASE = Path(r"D:\DataFlow-AI")

FORECAST_DB = BASE / "data/streaming/live_forecasts.db"
MONITOR_DB = BASE / "data/streaming/performance_monitor.db"

TOPIC = "electricity-demand-full"
GROUP = "dataflow-live-forecast-v1"

# Investigation threshold for this demonstration.
# Not a universally appropriate forecasting threshold.
MAE_ALERT_THRESHOLD_MW = 150.0
MIN_EVALUATED = 100


def check_kafka_lag():
    command = [
        "docker", "compose", "exec", "-T", "kafka",
        "/opt/kafka/bin/kafka-consumer-groups.sh",
        "--bootstrap-server", "localhost:9092",
        "--describe",
        "--group", GROUP
    ]

    try:
        result = subprocess.run(
            command,
            cwd=BASE,
            capture_output=True,
            text=True,
            timeout=30,
            check=True
        )

        partitions = []

        for line in result.stdout.splitlines():
            parts = line.split()

            # Format:
            # GROUP TOPIC PARTITION CURRENT-OFFSET
            # LOG-END-OFFSET LAG ...
            if len(parts) < 6:
                continue

            if parts[0] != GROUP or parts[1] != TOPIC:
                continue

            try:
                partition = int(parts[2])
                current_offset = int(parts[3])
                end_offset = int(parts[4])
                lag = int(parts[5])
            except ValueError:
                continue

            partitions.append({
                "partition": partition,
                "current_offset": current_offset,
                "end_offset": end_offset,
                "lag": lag
            })

        if not partitions:
            return {
                "available": False,
                "lag": None,
                "error": "No committed offset rows found"
            }

        return {
            "available": True,
            "lag": sum(p["lag"] for p in partitions),
            "partitions": partitions,
            "error": None
        }

    except (
        subprocess.TimeoutExpired,
        subprocess.CalledProcessError,
        FileNotFoundError
    ) as error:
        return {
            "available": False,
            "lag": None,
            "error": str(error)
        }


def calculate_forecast_metrics():
    if not FORECAST_DB.exists():
        raise FileNotFoundError(
            f"Forecast database not found: {FORECAST_DB}"
        )

    with closing(sqlite3.connect(FORECAST_DB)) as db:
        readings = db.execute(
            "SELECT COUNT(*) FROM readings WHERE topic = ?",
            (TOPIC,)
        ).fetchone()[0]

        forecasts = pd.read_sql_query(
            """
            SELECT
                f.timestamp,
                f.target_timestamp,
                f.predicted_next_hour_mw,
                r.actual_load_mw AS actual_next_hour_mw
            FROM forecasts f
            LEFT JOIN readings r
              ON r.topic = f.topic
             AND r.timestamp = f.target_timestamp
            WHERE f.topic = ?
            ORDER BY f.timestamp
            """,
            db,
            params=(TOPIC,)
        )

    evaluated = forecasts.dropna(
        subset=[
            "predicted_next_hour_mw",
            "actual_next_hour_mw"
        ]
    )

    if evaluated.empty:
        mae = None
        rmse = None
    else:
        errors = (
            evaluated["actual_next_hour_mw"]
            - evaluated["predicted_next_hour_mw"]
        ).to_numpy(dtype=float)

        if not np.isfinite(errors).all():
            raise ValueError("Non-finite forecast errors")

        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors ** 2)))

    return {
        "readings": int(readings),
        "forecasts": int(len(forecasts)),
        "evaluated": int(len(evaluated)),
        "mae_mw": mae,
        "rmse_mw": rmse
    }


def monitor():
    metrics = calculate_forecast_metrics()
    kafka = check_kafka_lag()

    flags = []

    if not kafka["available"]:
        flags.append("KAFKA_LAG_UNAVAILABLE")

    if metrics["evaluated"] < MIN_EVALUATED:
        flags.append("INSUFFICIENT_EVALUATION_DATA")

    elif metrics["mae_mw"] > MAE_ALERT_THRESHOLD_MW:
        flags.append("ELEVATED_FORECAST_ERROR")

    snapshot = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "topic": TOPIC,
        "consumer_group": GROUP,
        "evaluation_mode": "historical_replay",
        **metrics,
        "kafka_lag": kafka["lag"],
        "kafka_lag_available": kafka["available"],
        "kafka_error": kafka["error"],
        "flags": flags
    }

    MONITOR_DB.parent.mkdir(
        parents=True, exist_ok=True
    )

    with closing(sqlite3.connect(MONITOR_DB)) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                readings INTEGER NOT NULL,
                forecasts INTEGER NOT NULL,
                evaluated INTEGER NOT NULL,
                mae_mw REAL,
                rmse_mw REAL,
                kafka_lag INTEGER,
                details_json TEXT NOT NULL
            )
        """)

        with db:
            db.execute(
                """
                INSERT INTO snapshots (
                    timestamp_utc,
                    readings,
                    forecasts,
                    evaluated,
                    mae_mw,
                    rmse_mw,
                    kafka_lag,
                    details_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot["timestamp_utc"],
                    snapshot["readings"],
                    snapshot["forecasts"],
                    snapshot["evaluated"],
                    snapshot["mae_mw"],
                    snapshot["rmse_mw"],
                    snapshot["kafka_lag"],
                    json.dumps(snapshot)
                )
            )

    print("\n========== KAFKA PERFORMANCE MONITOR ==========")
    print("Stored readings:", snapshot["readings"])
    print("Stored forecasts:", snapshot["forecasts"])
    print("Evaluated forecasts:", snapshot["evaluated"])

    if snapshot["mae_mw"] is not None:
        print(f"MAE: {snapshot['mae_mw']:.2f} MW")
        print(f"RMSE: {snapshot['rmse_mw']:.2f} MW")
    else:
        print("MAE / RMSE: unavailable")

    if kafka["available"]:
        print("Kafka consumer lag:", kafka["lag"])
    else:
        print("Kafka consumer lag: unavailable")
        print("Reason:", kafka["error"])

    print("Investigation flags:", flags or ["NONE"])
    print("Snapshot saved:", MONITOR_DB)


if __name__ == "__main__":
    monitor()

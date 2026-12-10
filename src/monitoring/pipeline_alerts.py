
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sqlite3
import time

BASE = Path(r"D:\DataFlow-AI")
SOURCE_DB = BASE / "data/streaming/reliable_live_v2.db"
MONITOR_DB = BASE / "data/streaming/pipeline_monitor.db"

ISSUE_TYPES = [
    "GAP",
    "LATE_EVENT",
    "DUPLICATE",
    "CONFLICT",
    "WEATHER_MISSING",
    "BAD_EVENT"
]


def monitor():
    if not SOURCE_DB.exists():
        raise FileNotFoundError(
            f"Source database not found: {SOURCE_DB}"
        )

    # Read the real Phase 25 database schema.
    with sqlite3.connect(SOURCE_DB) as source:
        rows = source.execute("""
            SELECT status, COUNT(*)
            FROM event_log
            GROUP BY status
        """).fetchall()

        counts = dict(rows)

        readings = source.execute(
            "SELECT COUNT(*) FROM readings"
        ).fetchone()[0]

        forecasts = source.execute(
            "SELECT COUNT(*) FROM forecasts"
        ).fetchone()[0]

        latest_offset = source.execute("""
            SELECT MAX(kafka_offset)
            FROM event_log
        """).fetchone()[0]

    total_events = sum(counts.values())
    total_issues = sum(
        counts.get(issue, 0)
        for issue in ISSUE_TYPES
    )

    now = datetime.now(timezone.utc).isoformat()

    snapshot = {
        "timestamp_utc": now,
        "events": total_events,
        "readings": readings,
        "forecasts": forecasts,
        "issues": total_issues,
        "latest_offset": latest_offset,
        "status_counts": counts,
        "mode": "historical_fault_simulation"
    }

    MONITOR_DB.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with sqlite3.connect(MONITOR_DB) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                events INTEGER NOT NULL,
                readings INTEGER NOT NULL,
                forecasts INTEGER NOT NULL,
                issues INTEGER NOT NULL,
                metrics_json TEXT NOT NULL
            )
        """)

        previous = db.execute("""
            SELECT events, issues
            FROM snapshots
            ORDER BY id DESC
            LIMIT 1
        """).fetchone()

        # Compare against previous monitoring snapshot.
        if previous:
            new_events = max(0, total_events - previous[0])
            new_issues = max(0, total_issues - previous[1])
        else:
            new_events = total_events
            new_issues = total_issues

        alerts = []

        if new_issues > 0:
            alerts.append(
                f"{new_issues} newly observed "
                "fault-status events"
            )

        if counts.get("BAD_EVENT", 0) > 0:
            alerts.append(
                "Malformed events exist in audit history"
            )

        snapshot["new_events"] = new_events
        snapshot["new_issues"] = new_issues
        snapshot["alerts"] = alerts

        db.execute("""
            INSERT INTO snapshots (
                timestamp_utc, events, readings,
                forecasts, issues, metrics_json
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            now,
            total_events,
            readings,
            forecasts,
            total_issues,
            json.dumps(snapshot)
        ))

    print("\n========== DATAFLOW MONITOR ==========")
    print("Recorded events:", total_events)
    print("Accepted readings:", readings)
    print("Forecasts:", forecasts)
    print("Total fault-status events:", total_issues)
    print("New events since last snapshot:", new_events)
    print("New issues since last snapshot:", new_issues)

    print("\nEvent outcomes:")
    for status, count in sorted(counts.items()):
        print(f"{status}: {count}")

    print("\nAlerts:")
    if alerts:
        for alert in alerts:
            print("ALERT:", alert)
    else:
        print("No new fault-status alerts")

    print("\nMonitoring database:", MONITOR_DB)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--watch", action="store_true"
    )
    parser.add_argument(
        "--interval", type=int, default=60
    )
    args = parser.parse_args()

    if args.interval < 1:
        parser.error("--interval must be positive")

    if args.watch:
        print("Monitoring enabled. Ctrl+C to stop.")
        try:
            while True:
                monitor()
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nMonitoring stopped.")
    else:
        monitor()


from pathlib import Path
from collections import Counter
from contextlib import closing
import math
import sqlite3
import tempfile

import joblib
import numpy as np
import pandas as pd
import sklearn

BASE = Path(r"D:\DataFlow-AI")

SOURCE_DB = BASE / "data/streaming/electricity_events.db"
MODEL_FILE = BASE / "models/dataflow_random_forest_v1.joblib"
WEATHER_FILE = BASE / "data/silver/weather_clean.csv"

TOPIC_PREFIX = "electricity-demand-full:"

WEATHER_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "cloud_cover"
]

print("\n========== WEATHER AVAILABILITY TEST ==========")

if sklearn.__version__ != "1.6.1":
    raise RuntimeError(
        "Run with .venv-model and scikit-learn 1.6.1"
    )

bundle = joblib.load(MODEL_FILE)
model = bundle["model"]
features = list(bundle["features"])

if features != list(model.feature_names_in_):
    raise ValueError("Model feature schema mismatch")

# 1. Read 220 original electricity observations.
with closing(sqlite3.connect(SOURCE_DB)) as db:
    source_rows = db.execute(
        """
        SELECT timestamp, actual_load_mw
        FROM electricity_events
        WHERE substr(event_id, 1, ?) = ?
        ORDER BY timestamp
        LIMIT 220
        """,
        (len(TOPIC_PREFIX), TOPIC_PREFIX)
    ).fetchall()

if len(source_rows) != 220:
    raise ValueError("Expected 220 source observations")

source = [
    (pd.Timestamp(ts).tz_convert("UTC"), float(load))
    for ts, load in source_rows
]

# 2. Read archived weather observations.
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

# 3. Construct a controlled message arrival sequence.
events = []

for i, (ts, load) in enumerate(source):

    # Deliberately delay hour 180.
    if i != 180:
        events.append((
            ts, load,
            ts + pd.Timedelta(minutes=15)
        ))

    # Publish a duplicate after hour 175.
    if i == 175:
        events.append((
            ts, load,
            ts + pd.Timedelta(minutes=16)
        ))

    # Deliver the missing hour after hour 200.
    if i == 200:
        late_ts, late_load = source[180]
        events.append((
            late_ts,
            late_load,
            ts + pd.Timedelta(minutes=16)
        ))

    # Publish a conflicting correction to hour 190.
    if i == 210:
        corrected_ts, corrected_load = source[190]
        events.append((
            corrected_ts,
            corrected_load + 50.0,
            ts + pd.Timedelta(minutes=16)
        ))

print("Simulated arrival events:", len(events))


def construct_features(ts, loads, weather_values):
    hour = ts.hour
    day = ts.dayofweek

    values = np.asarray(loads, dtype=float)

    row = {
        "hour": hour,
        "day_of_week": day,
        "month": ts.month,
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
        "rolling_std_24": np.std(
            values[-24:], ddof=1
        ),
        "rolling_mean_168": np.mean(values[-168:])
    }

    for column in WEATHER_COLUMNS:
        row[column] = float(weather_values[column])

    X = pd.DataFrame([row], columns=features)

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Invalid model input")

    return X


def contiguous_history(db, current_ts):
    rows = db.execute(
        """
        SELECT timestamp, actual_load_mw
        FROM readings
        WHERE timestamp <= ?
        ORDER BY timestamp DESC
        LIMIT 169
        """,
        (current_ts.isoformat(),)
    ).fetchall()

    if len(rows) < 169:
        return None

    rows.reverse()

    times = [
        pd.Timestamp(row[0]).tz_convert("UTC")
        for row in rows
    ]

    # Verify every hour is present.
    for index, timestamp in enumerate(times):
        expected = (
            current_ts
            - pd.Timedelta(hours=168 - index)
        )

        if timestamp != expected:
            return None

    return [float(row[1]) for row in rows]


# 4. Use a temporary isolated SQLite database.
with tempfile.TemporaryDirectory(
    prefix="dataflow-weather-test-"
) as folder:

    test_db = Path(folder) / "availability.db"

    with closing(sqlite3.connect(test_db)) as db:

        db.executescript("""
        CREATE TABLE readings (
            timestamp TEXT PRIMARY KEY,
            actual_load_mw REAL NOT NULL
        );

        CREATE TABLE forecasts (
            timestamp TEXT PRIMARY KEY,
            predicted_next_hour_mw REAL NOT NULL
        );

        CREATE TABLE event_log (
            event_number INTEGER PRIMARY KEY,
            timestamp TEXT NOT NULL,
            status TEXT NOT NULL
        );
        """)

        latest_accepted = None
        counts = Counter()

        for number, (ts, load, arrival_time) in enumerate(
            events, start=1
        ):

            if not math.isfinite(load) or load < 0:
                raise ValueError("Invalid source load")

            timestamp_text = ts.isoformat()

            existing = db.execute(
                """
                SELECT actual_load_mw
                FROM readings
                WHERE timestamp = ?
                """,
                (timestamp_text,)
            ).fetchone()

            prediction = None
            new_reading = False

            if existing is not None:
                if np.isclose(
                    existing[0], load,
                    atol=1e-6, rtol=0
                ):
                    status = "DUPLICATE"
                else:
                    status = "CONFLICT"

            else:
                new_reading = True

                if (
                    latest_accepted is not None
                    and ts < latest_accepted
                ):
                    status = "LATE_EVENT"

                else:
                    status = "WARMUP"

                # Store the reading before checking history.
                with db:
                    db.execute(
                        """
                        INSERT INTO readings
                        (timestamp, actual_load_mw)
                        VALUES (?, ?)
                        """,
                        (timestamp_text, load)
                    )

                if (
                    latest_accepted is None
                    or ts > latest_accepted
                ):
                    latest_accepted = ts

                if status != "LATE_EVENT":
                    loads = contiguous_history(db, ts)

                    if loads is None:
                        previous_count = db.execute(
                            """
                            SELECT COUNT(*)
                            FROM readings
                            WHERE timestamp <= ?
                            """,
                            (timestamp_text,)
                        ).fetchone()[0]

                        if previous_count >= 169:
                            status = "HISTORY_GAP"

                    else:
                        w = weather_lookup.get(ts)

                        # Simulated publication times:
                        # normally 10 minutes after hour;
                        # hour 205 delayed by 2 hours.
                        availability_time = (
                            ts + pd.Timedelta(minutes=10)
                        )

                        if ts == source[205][0]:
                            availability_time = (
                                ts + pd.Timedelta(hours=2)
                            )

                        if (
                            w is None
                            or arrival_time < availability_time
                        ):
                            status = "WEATHER_UNAVAILABLE"

                        elif not all(
                            np.isfinite(float(w[column]))
                            for column in WEATHER_COLUMNS
                        ):
                            status = "WEATHER_UNAVAILABLE"

                        else:
                            X = construct_features(
                                ts, loads, w
                            )

                            prediction = float(
                                model.predict(X)[0]
                            )

                            status = "FORECAST"

            # Record decisions and forecasts.
            with db:
                if prediction is not None:
                    db.execute(
                        """
                        INSERT INTO forecasts
                        (
                            timestamp,
                            predicted_next_hour_mw
                        )
                        VALUES (?, ?)
                        """,
                        (timestamp_text, prediction)
                    )

                db.execute(
                    """
                    INSERT INTO event_log
                    (event_number, timestamp, status)
                    VALUES (?, ?, ?)
                    """,
                    (number, timestamp_text, status)
                )

            counts[status] += 1

        reading_count = db.execute(
            "SELECT COUNT(*) FROM readings"
        ).fetchone()[0]

        forecast_count = db.execute(
            "SELECT COUNT(*) FROM forecasts"
        ).fetchone()[0]

        print("\n========== AVAILABILITY REPORT ==========")
        print("Accepted readings:", reading_count)
        print("Generated forecasts:", forecast_count)

        print("\nEvent outcomes:")
        for status, count in sorted(counts.items()):
            print(f"{status}: {count}")

        # Verify the controlled test scenario.
        expected = {
            "DUPLICATE": 1,
            "CONFLICT": 1,
            "LATE_EVENT": 1,
            "HISTORY_GAP": 20,
            "WEATHER_UNAVAILABLE": 1,
            "FORECAST": 30,
            "WARMUP": 168
        }

        assert dict(counts) == expected, (
            f"Unexpected event outcomes: {dict(counts)}"
        )
        assert reading_count == 220
        assert forecast_count == 30

        print("\nAvailability policy test: PASSED")
        print("Original project databases: unchanged")

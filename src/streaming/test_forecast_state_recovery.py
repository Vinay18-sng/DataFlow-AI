
from pathlib import Path
from collections import deque
from contextlib import closing
import sqlite3
import tempfile

import joblib
import numpy as np
import pandas as pd
import sklearn

BASE = Path(r"D:\DataFlow-AI")

SOURCE_DB = BASE / "data/streaming/live_forecasts.db"
MODEL_FILE = BASE / "models/dataflow_random_forest_v1.joblib"
WEATHER_FILE = BASE / "data/silver/weather_clean.csv"

TOPIC = "electricity-demand-full"

print("\n========== FORECAST STATE RECOVERY TEST ==========")

if sklearn.__version__ != "1.6.1":
    raise RuntimeError("Use .venv-model with sklearn 1.6.1")

bundle = joblib.load(MODEL_FILE)
model = bundle["model"]
features = list(bundle["features"])

if features != list(model.feature_names_in_):
    raise ValueError("Model feature schema mismatch")

# Load the first 600 already-verified observations.
with closing(sqlite3.connect(SOURCE_DB)) as source:
    rows = source.execute(
        """
        SELECT timestamp, actual_load_mw
        FROM readings
        WHERE topic = ?
        ORDER BY timestamp
        LIMIT 600
        """,
        (TOPIC,)
    ).fetchall()

    reference = pd.read_sql_query(
        """
        SELECT timestamp, predicted_next_hour_mw
        FROM forecasts
        WHERE topic = ?
        """,
        source,
        params=(TOPIC,)
    )

if len(rows) != 600:
    raise ValueError(
        f"Expected 600 source readings, found {len(rows)}"
    )

reference["timestamp"] = pd.to_datetime(
    reference["timestamp"], utc=True
)

reference = reference.set_index("timestamp")

weather_columns = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "cloud_cover"
]

weather = pd.read_csv(WEATHER_FILE)
weather["timestamp"] = pd.to_datetime(
    weather["timestamp"], utc=True
)

weather_lookup = weather.set_index("timestamp")[
    weather_columns
].to_dict(orient="index")


def make_features(timestamp, values):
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

    for col in weather_columns:
        row[col] = float(weather_lookup[timestamp][col])

    X = pd.DataFrame([row], columns=features)

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Invalid model features")

    return X


def process_batch(db_path, batch, label):
    """Reopen SQLite and recover rolling state each run."""

    with closing(sqlite3.connect(db_path)) as db:

        saved = db.execute(
            """
            SELECT timestamp, actual_load_mw
            FROM readings
            ORDER BY timestamp DESC
            LIMIT 169
            """
        ).fetchall()

        history = deque(maxlen=169)

        for timestamp_text, load in reversed(saved):
            timestamp = pd.Timestamp(timestamp_text)
            history.append((timestamp, float(load)))

        print(
            f"{label} - recovered history:",
            len(history)
        )

        generated = 0

        for timestamp_text, load in batch:
            timestamp = pd.Timestamp(timestamp_text)

            if history:
                previous = history[-1][0]
                if (
                    timestamp - previous
                    != pd.Timedelta(hours=1)
                ):
                    raise ValueError("Broken hourly continuity")

            candidate = list(history)
            candidate.append((timestamp, float(load)))
            candidate = candidate[-169:]

            prediction = None

            if len(candidate) == 169:
                values = np.asarray(
                    [item[1] for item in candidate],
                    dtype=float
                )

                X = make_features(timestamp, values)
                prediction = float(model.predict(X)[0])

            # Persist both records atomically.
            with db:
                db.execute(
                    """
                    INSERT INTO readings
                    (timestamp, actual_load_mw)
                    VALUES (?, ?)
                    """,
                    (timestamp.isoformat(), float(load))
                )

                if prediction is not None:
                    db.execute(
                        """
                        INSERT INTO forecasts
                        (timestamp, predicted_next_hour_mw)
                        VALUES (?, ?)
                        """,
                        (timestamp.isoformat(), prediction)
                    )
                    generated += 1

            history.append((timestamp, float(load)))

        return generated


# A temporary isolated database protects the original.
with tempfile.TemporaryDirectory(
    prefix="dataflow-forecast-recovery-"
) as folder:

    test_db = Path(folder) / "forecast_recovery.db"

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
        """)

    print("\nTEST 1: Initial 300 events")
    first = process_batch(test_db, rows[:300], "First run")

    print("Initial forecasts:", first)

    print("\nTEST 2: Restart and process next 300 events")
    second = process_batch(
        test_db, rows[300:600], "Second run"
    )

    print("New forecasts after restart:", second)

    with closing(sqlite3.connect(test_db)) as db:
        saved_readings = db.execute(
            "SELECT COUNT(*) FROM readings"
        ).fetchone()[0]

        predictions = pd.read_sql_query(
            "SELECT * FROM forecasts ORDER BY timestamp",
            db
        )

    predictions["timestamp"] = pd.to_datetime(
        predictions["timestamp"], utc=True
    )

    matched = predictions.merge(
        reference.reset_index(),
        on="timestamp",
        how="inner",
        suffixes=("_recovered", "_original"),
        validate="one_to_one"
    )

    if len(matched) != len(predictions):
        raise ValueError("Reference forecasts are missing")

    difference = np.abs(
        matched["predicted_next_hour_mw_recovered"]
        - matched["predicted_next_hour_mw_original"]
    )

    parity = np.allclose(
        matched["predicted_next_hour_mw_recovered"],
        matched["predicted_next_hour_mw_original"],
        atol=1e-5,
        rtol=0
    )

    print("\n========== STATE RECOVERY SUMMARY ==========")
    print("Stored readings:", saved_readings)
    print("First run forecasts:", first)
    print("Second run forecasts:", second)
    print("Total forecasts:", len(predictions))
    print("Forecasts compared:", len(matched))
    print("Maximum prediction difference:", difference.max())
    print("Prediction parity:", "PASSED" if parity else "FAILED")

    if not (
        saved_readings == 600
        and first == 132
        and second == 300
        and len(predictions) == 432
        and parity
    ):
        raise RuntimeError("Forecast state recovery test FAILED")

    print("Forecast state recovery test: PASSED")


from pathlib import Path
from datetime import datetime, timezone
import json
import sqlite3

import numpy as np
import pandas as pd

BASE = Path(r"D:\DataFlow-AI")

DB_FILE = BASE / "data" / "streaming" / "stream_forecasts.db"
REFERENCE_FILE = BASE / "data" / "gold" / "test.csv"
OUTPUT_FILE = BASE / "artifacts" / "monitoring_report.json"

# Earlier full held-out test-set MAE
BASELINE_MAE = 71.5462

# Initial investigation thresholds, not universal rules
MAE_MULTIPLIER = 1.5
PSI_THRESHOLD = 0.20
MIN_RECORDS = 100


def calculate_psi(reference, current, bins=10):
    """Compare two numerical distributions using PSI."""

    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]

    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Insufficient data for PSI")

    edges = np.unique(
        np.quantile(
            reference,
            np.linspace(0, 1, bins + 1)
        )
    )

    if len(edges) < 3:
        raise ValueError(
            "Reference data has insufficient variation"
        )

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    # Smooth probabilities to avoid log(0)
    epsilon = 1e-6

    ref_pct = (ref_counts + epsilon) / (
        len(reference) + epsilon * len(ref_counts)
    )
    cur_pct = (cur_counts + epsilon) / (
        len(current) + epsilon * len(cur_counts)
    )

    return float(
        np.sum(
            (cur_pct - ref_pct)
            * np.log(cur_pct / ref_pct)
        )
    )


if not DB_FILE.exists():
    raise FileNotFoundError(
        "Prediction database not found. "
        "Run kafka_predictor.py first."
    )

# 1. Load the Kafka-generated forecast history
with sqlite3.connect(DB_FILE) as connection:
    forecasts = pd.read_sql_query(
        """
        SELECT
            target_timestamp,
            current_load_mw,
            actual_next_hour_mw,
            predicted_next_hour_mw
        FROM forecasts
        ORDER BY target_timestamp
        """,
        connection
    )

if forecasts.empty:
    raise ValueError("No forecasts found in database")

# 2. Load historical reference distribution
reference = pd.read_csv(
    REFERENCE_FILE,
    usecols=["load_current"]
)

forecasts["target_timestamp"] = pd.to_datetime(
    forecasts["target_timestamp"],
    utc=True
)

forecasts = forecasts.dropna(
    subset=[
        "current_load_mw",
        "actual_next_hour_mw",
        "predicted_next_hour_mw"
    ]
)

if len(forecasts) < MIN_RECORDS:
    raise ValueError(
        f"Need at least {MIN_RECORDS} forecasts; "
        f"found {len(forecasts)}"
    )

# 3. Calculate forecast performance
errors = (
    forecasts["actual_next_hour_mw"]
    - forecasts["predicted_next_hour_mw"]
)

mae = float(errors.abs().mean())
rmse = float(np.sqrt(np.mean(errors ** 2)))

# 4. Calculate input distribution shift
psi = calculate_psi(
    reference["load_current"],
    forecasts["current_load_mw"]
)

# 5. Generate investigation flags
performance_flag = mae > BASELINE_MAE * MAE_MULTIPLIER
distribution_flag = psi > PSI_THRESHOLD

flags = []

if performance_flag:
    flags.append("FORECAST_ERROR_ELEVATED")

if distribution_flag:
    flags.append("LOAD_DISTRIBUTION_SHIFT")

if not flags:
    flags.append("NO_THRESHOLD_EXCEEDED")

# 6. Save report
report = {
    "generated_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "evaluation_type": "historical_replay",
    "records_evaluated": int(len(forecasts)),
    "baseline_test_mae_mw": BASELINE_MAE,
    "current_batch_mae_mw": round(mae, 4),
    "current_batch_rmse_mw": round(rmse, 4),
    "load_psi": round(psi, 4),
    "performance_flag": bool(performance_flag),
    "distribution_flag": bool(distribution_flag),
    "flags": flags
}

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print("\n========== DATAFLOW AI MONITORING ==========")
print("Records evaluated:", len(forecasts))
print(f"Batch MAE: {mae:.2f} MW")
print(f"Batch RMSE: {rmse:.2f} MW")
print(f"Reference MAE: {BASELINE_MAE:.2f} MW")
print(f"Load distribution PSI: {psi:.4f}")

print("\nInvestigation flags:")
for flag in flags:
    print("-", flag)

print("\nReport saved to:", OUTPUT_FILE)
print("Monitoring completed!")

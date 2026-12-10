
from pathlib import Path
import json

import mlflow

BASE = Path(r"D:\DataFlow-AI")
REPORT = BASE / "artifacts/retraining_candidate_v2.json"
MODEL = BASE / "models/dataflow_random_forest_candidate_v2.joblib"

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT = "DataFlow-AI-Forecasting"

if not REPORT.exists() or not MODEL.exists():
    raise FileNotFoundError(
        "Run retrain_model.py before MLflow logging"
    )

report = json.loads(
    REPORT.read_text(encoding="utf-8")
)

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT)

with mlflow.start_run(
    run_name="RandomForest-Candidate-v2"
) as run:

    mlflow.log_params(report["parameters"])

    mlflow.log_metrics({
        "original_validation_mae_mw":
            report["original_validation_mae_mw"],
        "original_validation_rmse_mw":
            report["original_validation_rmse_mw"],
        "candidate_validation_mae_mw":
            report["candidate_validation_mae_mw"],
        "candidate_validation_rmse_mw":
            report["candidate_validation_rmse_mw"],
        "mae_improvement_pct":
            report["mae_improvement_pct"]
    })

    mlflow.set_tags({
        "dataset": "OPSD Austria",
        "model_type": "RandomForestRegressor",
        "candidate_status": (
            "review_required"
            if report["eligible_for_review"]
            else "not_eligible"
        ),
        "deployment": "not_deployed",
        "training_sklearn_version":
            report["sklearn_version"]
    })

    # Log the serialized model as a file artifact.
    # Do not deserialize it in this environment.
    mlflow.log_artifact(
        str(MODEL),
        artifact_path="candidate_model"
    )

    mlflow.log_artifact(
        str(REPORT),
        artifact_path="evaluation_report"
    )

    print("\n========== MLFLOW RETRAINING ==========")
    print("Run ID:", run.info.run_id)
    print("Experiment:", EXPERIMENT)
    print("Candidate logged successfully")
    print("Model automatically deployed: NO")

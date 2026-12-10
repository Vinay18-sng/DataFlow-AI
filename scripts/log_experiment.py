
from pathlib import Path
import mlflow

BASE_DIR = Path(r"D:\DataFlow-AI")
MODEL_PATH = (
    BASE_DIR / "models"
    / "dataflow_random_forest_v1.joblib"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

mlflow.set_tracking_uri("http://127.0.0.1:5000")

mlflow.set_experiment(experiment_id="2")

with mlflow.start_run(run_name="RandomForest-v1"):

    mlflow.set_tags({
        "project": "DataFlow AI",
        "model_type": "RandomForestRegressor",
        "data": "Austrian Electricity Demand",
        "forecast_horizon": "1 hour",
        "run_type": "historical_result_import"
    })

    mlflow.log_params({
        "n_estimators": 100,
        "max_depth": 15,
        "min_samples_leaf": 3,
        "random_state": 42,
        "feature_count": 23
    })

    mlflow.log_metrics({
        "validation_mae_mw": 59.08,
        "validation_rmse_mw": 80.09,
        "test_mae_mw": 71.5462,
        "test_rmse_mw": 97.55,
        "test_r2": 0.9952,
        "test_mae_improvement_pct": 72.22
    })

    mlflow.log_artifact(
        str(MODEL_PATH),
        artifact_path="model"
    )

    print("MLflow run ID:", mlflow.active_run().info.run_id)

print("\nExperiment logged successfully!")

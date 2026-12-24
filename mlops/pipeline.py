# Orchestrate calibration, monitoring and conditional model retraining

from pathlib import Path
import argparse
import json
import subprocess

import mlflow
import pandas as pd

from prefect import flow, task

from mlops.calibration import (
    calibrate_intervals,
    calibrate_classification
)

from mlops.drift import run_drift_detection
from mlops.retraining import retrain_candidate

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "reports/metrics"

TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"


@task(name="Validate Input Datasets", retries=1)
def validate_inputs():

    paths = [
        ROOT / "data/gold/camels_features.parquet",
        ROOT / "data/gold/wastewater_features.parquet",
        ROOT / "data/gold/uncertainty/streamflow_validation_intervals.parquet",
        ROOT / "data/gold/uncertainty/streamflow_test_intervals.parquet"
    ]

    paths.extend([
        ROOT / "data/gold/predictions"
        / f"target_high_flow_{horizon}d.parquet"
        for horizon in [1, 3, 7]
    ])

    for path in paths:

        if not path.exists():
            raise FileNotFoundError(path)

    print("Input validation completed")


@task(name="Conformal Prediction Calibration", log_prints=True)
def uncertainty_task():

    calibrate_intervals()


@task(name="Classification Probability Calibration", log_prints=True)
def probability_task():

    calibrate_classification()


@task(name="Feature and Prediction Drift", log_prints=True)
def drift_task():

    return run_drift_detection()


@task(name="NannyML Performance Monitoring", log_prints=True)
def nanny_task():

    subprocess.run([
        str(ROOT / ".venv-nanny/bin/python"),
        "-m",
        "mlops.nanny_monitor"
    ], cwd=ROOT, check=True)

    with open(
        METRICS / "nannyml_alert.json"
    ) as file:

        return json.load(file)


@task(name="Challenger Training", log_prints=True)
def retraining_task():

    return retrain_candidate()


@task(name="MLflow Experiment Logging")
def log_results(summary, retrained):

    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_experiment(
        "Water-Wastewater-Predictive-Intelligence"
    )

    with mlflow.start_run(
        run_name="Phase11_MLOps_Monitoring"
    ):

        mlflow.log_params({
            "monitoring_type": "historical_replay",
            "conformal_alpha": 0.10,
            "psi_threshold": 0.25,
            "automatic_promotion": False
        })

        for key, value in summary.items():

            if isinstance(value, (int, float, bool)):

                mlflow.log_metric(
                    key,
                    float(value)
                )

        calibration = pd.read_csv(
            METRICS / "conformal_evaluation.csv"
        )

        calibrated = calibration.iloc[-1]

        mlflow.log_metrics({
            "conformal_coverage": float(
                calibrated["empirical_coverage"]
            ),
            "conformal_interval_width": float(
                calibrated["mean_interval_width"]
            ),
            "conformal_winkler_score": float(
                calibrated["winkler_score"]
            )
        })

        reports = [
            "conformal_evaluation.csv",
            "conformal_catchment_evaluation.csv",
            "probability_calibration_results.csv",
            "model_drift_report.csv",
            "monitoring_summary.json",
            "nannyml_performance_estimation.csv"
        ]

        if retrained:

            reports.extend([
                "champion_challenger_evaluation.csv",
                "model_promotion_decision.json"
            ])

        for filename in reports:

            mlflow.log_artifact(
                str(METRICS / filename)
            )


@flow(
    name="Water Infrastructure MLOps Pipeline",
    log_prints=True
)
def monitoring_pipeline(force_retrain=False):

    validate_inputs()

    uncertainty_task()

    probability_task()

    summary = drift_task()

    nanny_results = nanny_task()

    summary["nannyml_alert"] = nanny_results["nannyml_alert"]

    retrain = bool(
        summary["drift_alert"]
        or summary["nannyml_alert"]
        or force_retrain
    )

    summary["retraining_triggered"] = retrain
    summary["manual_retraining_request"] = force_retrain

    if retrain:

        decision = retraining_task()

        summary["challenger_recommended"] = (
            decision["challenger_recommended_for_review"]
        )

    else:

        print("No retraining required")

    with open(
        METRICS / "monitoring_summary.json", "w"
    ) as file:

        json.dump(summary, file, indent=4)

    log_results(summary, retrain)

    print("Monitoring pipeline completed")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--force-retrain",
        action="store_true"
    )

    args = parser.parse_args()

    monitoring_pipeline(
        force_retrain=args.force_retrain
    )
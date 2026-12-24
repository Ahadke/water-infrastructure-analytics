# Implement conformal calibration for streamflow prediction intervals

from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score,
    average_precision_score,
    log_loss
)

ROOT = Path(__file__).resolve().parents[1]

GOLD = ROOT / "data/gold"
METRICS = ROOT / "reports/metrics"
OUTPUT = GOLD / "calibration"
MODELS = ROOT / "models/calibration"

OUTPUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
METRICS.mkdir(parents=True, exist_ok=True)


def conformal_radius(scores, alpha=0.10):

    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]

    n = len(scores)

    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between zero and one")

    rank = math.ceil((n + 1) * (1 - alpha))

    if n == 0 or rank > n:
        raise ValueError("Insufficient calibration observations")

    return float(np.sort(scores)[rank - 1])


def interval_metrics(actual, lower, upper, alpha=0.10):

    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    width = upper - lower

    covered = (
        (actual >= lower) &
        (actual <= upper)
    )

    winkler = (
        width
        + (2 / alpha) * np.maximum(lower - actual, 0)
        + (2 / alpha) * np.maximum(actual - upper, 0)
    )

    scale = np.mean(np.abs(actual))

    return {
        "observations": len(actual),
        "nominal_coverage": 1 - alpha,
        "empirical_coverage": covered.mean(),
        "mean_interval_width": width.mean(),
        "median_interval_width": np.median(width),
        "normalized_mean_width": (
            width.mean() / scale if scale > 0 else np.nan
        ),
        "winkler_score": winkler.mean()
    }


def calibrate_intervals():

    validation = pd.read_parquet(
        GOLD / "uncertainty/streamflow_validation_intervals.parquet"
    )

    test = pd.read_parquet(
        GOLD / "uncertainty/streamflow_test_intervals.parquet"
    )

    required = ["actual", "lower_05", "upper_95"]

    validation = validation.dropna(subset=required)
    test = test.dropna(subset=required).copy()

    validation["date"] = pd.to_datetime(validation["date"])
    test["date"] = pd.to_datetime(test["date"])

    if "target_date" in validation.columns:
        validation = validation[
            pd.to_datetime(validation["target_date"])
            < test["date"].min()
        ]

    scores = np.maximum.reduce([
        validation["lower_05"] - validation["actual"],
        validation["actual"] - validation["upper_95"],
        np.zeros(len(validation))
    ])

    radius = conformal_radius(scores, alpha=0.10)

    test["conformal_lower"] = (
        test["lower_05"] - radius
    ).clip(lower=0)

    test["conformal_upper"] = (
        test["upper_95"] + radius
    )

    test["conformal_covered"] = (
        (test["actual"] >= test["conformal_lower"])
        & (test["actual"] <= test["conformal_upper"])
    )

    results = pd.DataFrame([

        {
            "method": "Quantile Regression",
            **interval_metrics(
                test["actual"],
                test["lower_05"],
                test["upper_95"]
            )
        },

        {
            "method": "Conformalized Quantile Regression",
            **interval_metrics(
                test["actual"],
                test["conformal_lower"],
                test["conformal_upper"]
            )
        }

    ])

    catchment_results = []

    for gauge_id, group in test.groupby("gauge_id"):

        catchment_results.append({
            "gauge_id": gauge_id,
            **interval_metrics(
                group["actual"],
                group["conformal_lower"],
                group["conformal_upper"]
            )
        })

    results.to_csv(
        METRICS / "conformal_evaluation.csv",
        index=False
    )

    pd.DataFrame(catchment_results).to_csv(
        METRICS / "conformal_catchment_evaluation.csv",
        index=False
    )

    test.to_parquet(
        OUTPUT / "streamflow_conformal_intervals.parquet",
        index=False
    )

    with open(MODELS / "conformal_parameters.json", "w") as file:

        json.dump({
            "alpha": 0.10,
            "radius": radius,
            "calibration_observations": len(validation)
        }, file, indent=4)

    print(results.to_string(index=False))

    return results

# Calibrate historical high-flow classification probabilities

def probability_logit(probabilities):

    probabilities = np.clip(
        np.asarray(probabilities, dtype=float),
        1e-6,
        1 - 1e-6
    )

    return np.log(
        probabilities / (1 - probabilities)
    ).reshape(-1, 1)


def expected_calibration_error(actual, probabilities, bins=10):

    actual = np.asarray(actual)
    probabilities = np.asarray(probabilities)

    edges = np.linspace(0, 1, bins + 1)

    indices = np.clip(
        np.digitize(probabilities, edges) - 1,
        0,
        bins - 1
    )

    error = 0.0

    for index in range(bins):

        mask = indices == index

        if mask.any():

            error += (
                mask.mean()
                * abs(
                    actual[mask].mean()
                    - probabilities[mask].mean()
                )
            )

    return float(error)


def probability_metrics(actual, probabilities):

    return {
        "ROC_AUC": roc_auc_score(actual, probabilities),
        "PR_AUC": average_precision_score(actual, probabilities),
        "Brier_Score": brier_score_loss(actual, probabilities),
        "Log_Loss": log_loss(
            actual,
            probabilities,
            labels=[0, 1]
        ),
        "ECE": expected_calibration_error(
            actual,
            probabilities
        )
    }


def calibrate_classification():

    results = []

    for horizon in [1, 3, 7]:

        df = pd.read_parquet(
            GOLD / "predictions"
            / f"target_high_flow_{horizon}d.parquet"
        )

        df = df.dropna(
            subset=["date", "actual", "risk_score", "predicted"]
        ).copy()

        df["date"] = pd.to_datetime(df["date"])

        df = df.sort_values("date").reset_index(drop=True)

        dates = sorted(df["date"].unique())

        first_cut = pd.Timestamp(dates[int(len(dates) * 0.40)])
        second_cut = pd.Timestamp(dates[int(len(dates) * 0.70)])

        calibration = df[
            df["date"] + pd.Timedelta(days=horizon) < first_cut
        ].copy()

        monitoring = df[
            (df["date"] >= first_cut)
            & (
                df["date"] + pd.Timedelta(days=horizon)
                < second_cut
            )
        ].copy()

        holdout = df[
            df["date"] >= second_cut
        ].copy()

        if calibration["actual"].nunique() != 2:
            raise ValueError(
                f"{horizon}d calibration needs both classes"
            )

        if holdout["actual"].nunique() != 2:
            raise ValueError(
                f"{horizon}d holdout needs both classes"
            )

        model = LogisticRegression(
            random_state=42
        )

        model.fit(
            probability_logit(calibration["risk_score"]),
            calibration["actual"].astype(int)
        )

        for group, name in [
            (calibration, "reference"),
            (monitoring, "monitoring"),
            (holdout, "holdout")
        ]:

            group["calibrated_probability"] = (
                model.predict_proba(
                    probability_logit(group["risk_score"])
                )[:, 1]
            )

            group["monitoring_period"] = name

        results.extend([

            {
                "horizon": f"{horizon}d",
                "method": "Uncalibrated",
                "observations": len(holdout),
                **probability_metrics(
                    holdout["actual"],
                    holdout["risk_score"]
                )
            },

            {
                "horizon": f"{horizon}d",
                "method": "Sigmoid Calibration",
                "observations": len(holdout),
                **probability_metrics(
                    holdout["actual"],
                    holdout["calibrated_probability"]
                )
            }

        ])

        pd.concat(
            [calibration, monitoring, holdout],
            ignore_index=True
        ).to_parquet(
            OUTPUT / f"high_flow_{horizon}d_calibrated.parquet",
            index=False
        )

        joblib.dump(
            model,
            MODELS / f"high_flow_{horizon}d_calibrator.joblib"
        )

    results = pd.DataFrame(results)

    results.to_csv(
        METRICS / "probability_calibration_results.csv",
        index=False
    )

    print(results.to_string(index=False))

    return results


if __name__ == "__main__":

    calibrate_intervals()

    calibrate_classification()
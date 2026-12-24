# Detect feature drift and retrospective model performance changes

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[1]

GOLD = ROOT / "data/gold"
METRICS = ROOT / "reports/metrics"


def calculate_psi(reference, current, bins=10):

    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]

    if len(reference) == 0 or len(current) == 0:
        return np.nan

    if np.min(reference) == np.max(reference):

        center = reference[0]
        epsilon = max(abs(center) * 1e-8, 1e-8)

        edges = [
            -np.inf,
            center - epsilon,
            center + epsilon,
            np.inf
        ]

    else:

        internal = np.unique(
            np.quantile(
                reference,
                np.linspace(0, 1, bins + 1)[1:-1]
            )
        )

        edges = np.concatenate([
            [-np.inf], internal, [np.inf]
        ])

    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]

    ref_pct = (ref_counts + 1e-6) / (
        ref_counts.sum() + len(ref_counts) * 1e-6
    )

    cur_pct = (cur_counts + 1e-6) / (
        cur_counts.sum() + len(cur_counts) * 1e-6
    )

    return float(
        np.sum(
            (cur_pct - ref_pct)
            * np.log(cur_pct / ref_pct)
        )
    )


def drift_status(psi):

    if not np.isfinite(psi):
        return "Unavailable"

    if psi >= 0.25:
        return "High Drift"

    if psi >= 0.10:
        return "Moderate Drift"

    return "Stable"


def load_monitoring_data():

    df = pd.read_parquet(
        GOLD / "calibration/high_flow_1d_calibrated.parquet"
    )

    df["date"] = pd.to_datetime(df["date"])
    df["gauge_id"] = df["gauge_id"].astype(str).str.zfill(8)

    return df


def run_drift_detection():

    df = load_monitoring_data()

    gold = pd.read_parquet(
        GOLD / "camels_features.parquet"
    )

    gold["date"] = pd.to_datetime(gold["date"])
    gold["gauge_id"] = gold["gauge_id"].astype(str).str.zfill(8)

    artifact = joblib.load(
        ROOT / "models/classification/target_high_flow_1d.joblib"
    )

    features = [
        feature
        for feature in artifact["features"]
        if feature in gold.columns
        and pd.api.types.is_numeric_dtype(gold[feature])
        and feature not in ["date", "gauge_id"]
    ]

    merged = df.merge(
        gold[["date", "gauge_id"] + features],
        on=["date", "gauge_id"],
        how="inner",
        validate="one_to_one"
    )

    reference = merged[
        merged["monitoring_period"] == "reference"
    ]

    current = merged[
        merged["monitoring_period"] == "monitoring"
    ]

    if reference.empty or current.empty:
        raise ValueError("Monitoring periods contain no observations")

    records = []

    for feature in features + ["risk_score"]:

        psi = calculate_psi(
            reference[feature],
            current[feature]
        )

        records.append({
            "feature": feature,
            "PSI": psi,
            "status": drift_status(psi),
            "reference_missing_rate": reference[feature].isna().mean(),
            "current_missing_rate": current[feature].isna().mean()
        })

    report = pd.DataFrame(records).sort_values(
        "PSI",
        ascending=False
    )

    report.to_csv(
        METRICS / "model_drift_report.csv",
        index=False
    )

    auc_reference = roc_auc_score(
        reference["actual"],
        reference["risk_score"]
    )

    auc_current = roc_auc_score(
        current["actual"],
        current["risk_score"]
    )

    pr_auc_current = average_precision_score(
        current["actual"],
        current["risk_score"]
    )

    significant_drift = int(
        (report["PSI"] >= 0.25).sum()
    )

    auc_drop = float(auc_reference - auc_current)

    summary = {
        "reference_roc_auc": float(auc_reference),
        "current_roc_auc": float(auc_current),
        "current_pr_auc": float(pr_auc_current),
        "roc_auc_drop": auc_drop,
        "max_psi": float(report["PSI"].max()),
        "features_with_high_drift": significant_drift,
        "drift_alert": bool(
            significant_drift > 0 or auc_drop > 0.10
        ),
        "reference_end": str(reference["date"].max()),
        "monitoring_end": str(current["date"].max()),
        "run_timestamp_seconds": time.time()
    }

    with open(
        METRICS / "monitoring_summary.json", "w"
    ) as file:

        json.dump(summary, file, indent=4, allow_nan=False)

    print(report.head(20).to_string(index=False))
    print(summary)

    return summary


if __name__ == "__main__":

    run_drift_detection()
# Train and evaluate a challenger model without replacing the champion

from pathlib import Path
import json

import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    recall_score,
    precision_score,
    f1_score,
    brier_score_loss
)

ROOT = Path(__file__).resolve().parents[1]

GOLD = ROOT / "data/gold"
METRICS = ROOT / "reports/metrics"
CANDIDATES = ROOT / "models/challengers"

CANDIDATES.mkdir(parents=True, exist_ok=True)


def evaluate_model(name, actual, probabilities, predicted):

    return {
        "model": name,
        "ROC_AUC": roc_auc_score(actual, probabilities),
        "PR_AUC": average_precision_score(actual, probabilities),
        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "F1": f1_score(
            actual, predicted, zero_division=0
        ),
        "Brier_Score": brier_score_loss(
            actual, probabilities
        )
    }


def retrain_candidate():

    gold = pd.read_parquet(
        GOLD / "camels_features.parquet"
    )

    predictions = pd.read_parquet(
        GOLD / "calibration/high_flow_1d_calibrated.parquet"
    )

    for df in [gold, predictions]:

        df["date"] = pd.to_datetime(df["date"])

        df["gauge_id"] = (
            df["gauge_id"]
            .astype(str)
            .str.zfill(8)
        )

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

    if not features:
        raise ValueError("No compatible numeric model features")

    merged = predictions.merge(
        gold[["date", "gauge_id"] + features],
        on=["date", "gauge_id"],
        how="inner",
        validate="one_to_one"
    )

    historical = merged[
        merged["monitoring_period"].isin([
            "reference", "monitoring"
        ])
    ].copy()

    holdout = merged[
        merged["monitoring_period"] == "holdout"
    ].copy()

    cutoff = holdout["date"].min()

    historical = historical[
        historical["date"] + pd.Timedelta(days=1) < cutoff
    ]

    training = historical[
        ["date", "gauge_id", "actual"] + features
    ].copy()

    target = "target_high_flow_1d"

    if target in gold.columns and "split" in gold.columns:

        original_training = gold[
            gold["split"].isin(["train", "validation"])
            & (
                gold["date"] + pd.Timedelta(days=1)
                < cutoff
            )
        ]

        original_training = original_training[
            ["date", "gauge_id", target] + features
        ].rename(columns={target: "actual"})

        training = pd.concat([
            original_training,
            training
        ], ignore_index=True)

    training = training.dropna(subset=["actual"])

    training = training[
        training["actual"].isin([0, 1])
    ].drop_duplicates(
        subset=["date", "gauge_id"],
        keep="last"
    )

    X_train = training[features].astype(float).replace(
        [np.inf, -np.inf], np.nan
    )

    y_train = training["actual"].astype(int)

    X_test = holdout[features].astype(float).replace(
        [np.inf, -np.inf], np.nan
    )

    y_test = holdout["actual"].astype(int)

    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Training and holdout need both classes")

    weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    challenger = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.05,
        max_leaf_nodes=31,
        random_state=42
    )

    challenger.fit(
        X_train,
        y_train,
        sample_weight=weights
    )

    probabilities = challenger.predict_proba(
        X_test
    )[:, 1]

    predicted = (probabilities >= 0.50).astype(int)

    champion_results = evaluate_model(
        "Existing Champion",
        y_test,
        holdout["risk_score"],
        holdout["predicted"].astype(int)
    )

    challenger_results = evaluate_model(
        "New Challenger",
        y_test,
        probabilities,
        predicted
    )

    results = pd.DataFrame([
        champion_results,
        challenger_results
    ])

    results["training_records"] = [
        np.nan,
        len(training)
    ]

    results["holdout_records"] = len(holdout)

    results.to_csv(
        METRICS / "champion_challenger_evaluation.csv",
        index=False
    )

    recommended = bool(
        challenger_results["PR_AUC"]
        > champion_results["PR_AUC"]

        and challenger_results["Recall"]
        >= champion_results["Recall"]
    )

    joblib.dump({
        "model": challenger,
        "features": features,
        "threshold": 0.50,
        "training_end": str(training["date"].max()),
        "status": "candidate"
    }, CANDIDATES / "high_flow_1d_challenger.joblib")

    decision = {
        "challenger_recommended_for_review": recommended,
        "human_approval_required": True,
        "champion_replaced": False,
        "holdout_start": str(cutoff)
    }

    with open(
        METRICS / "model_promotion_decision.json", "w"
    ) as file:

        json.dump(decision, file, indent=4)

    print(results.to_string(index=False))
    print(decision)

    return decision


if __name__ == "__main__":

    retrain_candidate()
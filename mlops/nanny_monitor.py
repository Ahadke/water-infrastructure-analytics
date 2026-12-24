# Estimate high-flow classification performance using NannyML

from pathlib import Path
import json

import pandas as pd
import nannyml as nml

ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "reports/metrics"
FIGURES = ROOT / "reports/figures"

df = pd.read_parquet(
    ROOT / "data/gold/calibration"
    / "high_flow_1d_calibrated.parquet"
)

df["date"] = pd.to_datetime(df["date"])

reference = df[
    df["monitoring_period"] == "reference"
].copy()

analysis = df[
    df["monitoring_period"] == "monitoring"
].copy()

reference["actual"] = reference["actual"].astype(int)
reference["predicted"] = reference["predicted"].astype(int)

analysis["predicted"] = analysis["predicted"].astype(int)

analysis = analysis.drop(columns=["actual"])

estimator = nml.CBPE(
    y_pred_proba="calibrated_probability",
    y_pred="predicted",
    y_true="actual",
    timestamp_column_name="date",
    metrics=[
        "roc_auc",
        "f1",
        "precision",
        "recall"
    ],
    chunk_size=max(
        100,
        min(1000, len(reference) // 8)
    ),
    problem_type="classification_binary"
)

estimator.fit(reference)

estimated = estimator.estimate(analysis)

results = estimated.filter(
    period="analysis"
).to_df()

results.columns = [
    "_".join(
        str(part) for part in column
        if str(part)
    )
    if isinstance(column, tuple)
    else str(column)
    for column in results.columns
]

results.to_csv(
    METRICS / "nannyml_performance_estimation.csv",
    index=False
)

alert_columns = [
    column
    for column in results.columns
    if column.endswith("_alert")
]

if not alert_columns:
    raise RuntimeError("NannyML alert columns were unavailable")

nannyml_alert = bool(
    results[alert_columns]
    .fillna(False)
    .eq(True)
    .any()
    .any()
)

with open(
    METRICS / "nannyml_alert.json", "w"
) as file:

    json.dump({
        "nannyml_alert": nannyml_alert,
        "monitoring_chunks": len(results)
    }, file, indent=4)

figure = estimated.plot()

figure.write_html(
    str(FIGURES / "nannyml_performance_monitoring.html")
)

print(results.to_string(index=False))
print("NannyML alert:", nannyml_alert)
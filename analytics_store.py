# Centralize access to predictions, metrics and analytical results

from pathlib import Path
import pandas as pd
import json
import duckdb

ROOT = Path(__file__).resolve().parent

GOLD = ROOT / "data/gold"
METRICS = ROOT / "reports/metrics"
MAPS = ROOT / "reports/maps"
PREDICTIONS = GOLD / "predictions"
DATABASE = ROOT / "data/water_analytics.duckdb"

FORECAST_TASKS = [
    "streamflow_1d",
    "streamflow_3d",
    "streamflow_7d",
    "influent_flow_1d",
    "effluent_bod_1d",
    "effluent_cod_1d"
]

RISK_HORIZONS = ["1d", "3d", "7d"]


def normalize_gauges(df):
    if "gauge_id" in df.columns:
        df["gauge_id"] = df["gauge_id"].astype(str).str.zfill(8)
    return df


def load_forecast(task):
    if task not in FORECAST_TASKS:
        raise ValueError("Invalid forecast task")

    df = pd.read_parquet(PREDICTIONS / f"{task}.parquet")
    return normalize_gauges(df)


def load_risk(horizon="1d"):
    if horizon not in RISK_HORIZONS:
        raise ValueError("Invalid forecast horizon")

    df = pd.read_parquet(
        PREDICTIONS / f"target_high_flow_{horizon}.parquet"
    )

    return normalize_gauges(df)


def load_anomalies():
    return pd.read_parquet(
        PREDICTIONS / "wastewater_anomalies.parquet"
    )


def load_metrics(filename):
    return pd.read_csv(
        METRICS / filename,
        dtype={"gauge_id": str}
    )


def load_optimization():
    return pd.read_parquet(
        GOLD / "optimization/pump_schedule.parquet"
    )


def load_uncertainty():
    df = pd.read_parquet(
        GOLD / "uncertainty/streamflow_test_intervals.parquet"
    )

    return normalize_gauges(df)


def query_database(query, parameters=None):
    with duckdb.connect(str(DATABASE), read_only=True) as con:
        return con.execute(
            query, parameters or []
        ).fetchdf()


def to_records(df):
    return json.loads(
        df.to_json(
            orient="records",
            date_format="iso"
        )
    )
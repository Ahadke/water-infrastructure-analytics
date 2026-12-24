
import pandas as pd
import numpy as np
import yaml

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_camels_unique_keys():

    df = pd.read_parquet(
        ROOT / "data/gold/camels_features.parquet"
    )

    assert not df.duplicated(
        ["gauge_id", "date"]
    ).any()


def test_wastewater_unique_dates():

    df = pd.read_parquet(
        ROOT / "data/gold/wastewater_features.parquet"
    )

    assert not df.duplicated(["date"]).any()


def test_temporal_split():

    df = pd.read_parquet(
        ROOT / "data/gold/camels_features.parquet"
    )

    train = df[df["split"] == "train"]
    validation = df[df["split"] == "validation"]
    test = df[df["split"] == "test"]

    assert train["date"].max() < validation["date"].min()
    assert validation["date"].max() < test["date"].min()


def test_optimization_water_balance():

    df = pd.read_parquet(
        ROOT / "data/gold/optimization/pump_schedule.parquet"
    )

    assert np.isclose(
        df["inflow_m3"].sum(),
        df["optimized_pumping_m3"].sum()
    )


def test_optimization_constraints():

    directory = ROOT / "data/gold/optimization"

    df = pd.read_parquet(
        directory / "pump_schedule.parquet"
    )

    with open(directory / "assumptions.yaml") as f:
        assumptions = yaml.safe_load(f)

    tolerance = 1e-5

    assert df["optimized_pumping_m3"].min() >= -tolerance

    assert (
        df["optimized_pumping_m3"].max()
        <= assumptions["pump_capacity_m3_per_hour"] + tolerance
    )

    assert df["optimized_storage_m3"].min() >= -tolerance

    assert (
        df["optimized_storage_m3"].max()
        <= assumptions["storage_capacity_m3"] + tolerance
    )

    assert np.isclose(
        df["optimized_storage_m3"].iloc[-1],
        assumptions["initial_storage_m3"]
    )


def test_optimization_cost():

    df = pd.read_parquet(
        ROOT / "data/gold/optimization/pump_schedule.parquet"
    )

    assert (
        df["optimized_cost"].sum()
        <= df["baseline_cost"].sum() + 1e-5
    )


def test_prediction_interval_order():

    df = pd.read_parquet(
        ROOT / "data/gold/uncertainty/streamflow_test_intervals.parquet"
    )

    assert not df.empty

    assert df[
        ["lower_05", "median_50", "upper_95"]
    ].notna().all().all()

    assert (df["lower_05"] <= df["median_50"]).all()
    assert (df["median_50"] <= df["upper_95"]).all()
    assert (df["lower_05"] >= 0).all()


def test_high_flow_score_range():

    df = pd.read_parquet(
        ROOT / "data/gold/predictions/target_high_flow_1d.parquet"
    )

    assert df["risk_score"].dropna().between(0, 1).all()

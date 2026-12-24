# Create a read-only REST API for water infrastructure analytics

from fastapi import FastAPI, HTTPException, Query

from analytics_store import (
    FORECAST_TASKS,
    RISK_HORIZONS,
    load_forecast,
    load_risk,
    load_anomalies,
    load_optimization,
    load_uncertainty,
    load_metrics,
    query_database,
    to_records
)

app = FastAPI(
    title="Water & Wastewater Predictive Intelligence",
    description="Historical water infrastructure analytics and model predictions",
    version="1.0.0"
)


def filter_results(df, gauge_id=None, limit=100):

    if gauge_id and "gauge_id" in df.columns:
        df = df[df["gauge_id"] == gauge_id.zfill(8)]

    if "date" in df.columns:
        df = df.sort_values("date")

    return to_records(df.tail(limit))


@app.get("/")
def home():
    return {
        "project": "Water & Wastewater Predictive Intelligence",
        "documentation": "/docs",
        "data_type": "Historical model predictions"
    }


@app.get("/api/health")
def health():
    return {"status": "healthy"}


@app.get("/api/forecasts")
def available_forecasts():
    return {"tasks": FORECAST_TASKS}


@app.get("/api/forecasts/{task}")
def forecasts(
    task: str,
    gauge_id: str | None = None,
    limit: int = Query(100, ge=1, le=10000)
):
    if task not in FORECAST_TASKS:
        raise HTTPException(404, "Forecast task not found")

    return filter_results(
        load_forecast(task),
        gauge_id,
        limit
    )


@app.get("/api/risk/{horizon}")
def high_flow_risk(
    horizon: str,
    gauge_id: str | None = None,
    limit: int = Query(100, ge=1, le=10000)
):
    if horizon not in RISK_HORIZONS:
        raise HTTPException(404, "Invalid forecast horizon")

    return filter_results(
        load_risk(horizon),
        gauge_id,
        limit
    )


@app.get("/api/wastewater/anomalies")
def wastewater_anomalies(
    limit: int = Query(100, ge=1, le=10000)
):
    return filter_results(
        load_anomalies(),
        limit=limit
    )


@app.get("/api/optimization")
def optimization():
    return to_records(load_optimization())


@app.get("/api/uncertainty")
def uncertainty(
    gauge_id: str | None = None,
    limit: int = Query(100, ge=1, le=10000)
):
    return filter_results(
        load_uncertainty(),
        gauge_id,
        limit
    )


@app.get("/api/metrics/forecasting")
def forecasting_metrics():
    return to_records(
        load_metrics("forecasting_test_results.csv")
    )


@app.get("/api/metrics/classification")
def classification_metrics():
    return to_records(
        load_metrics("classification_test_results.csv")
    )


@app.get("/api/metrics/optimization")
def optimization_metrics():
    return to_records(
        load_metrics("optimization_summary.csv")
    )


@app.get("/api/database/summary")
def database_summary():

    df = query_database("""
        SELECT 'CAMELS' AS dataset, COUNT(*) AS records
        FROM camels_gold

        UNION ALL

        SELECT 'Wastewater', COUNT(*)
        FROM wastewater_gold

        UNION ALL

        SELECT 'Catchments', COUNT(*)
        FROM catchment_geospatial
    """)

    return to_records(df)
# Water & Wastewater Predictive Intelligence

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-XGBoost%20%7C%20LightGBM-orange)
![Data Engineering](https://img.shields.io/badge/Data%20Engineering-PySpark-red)
![MLOps](https://img.shields.io/badge/MLOps-MLflow%20%7C%20DVC%20%7C%20Prefect-green)
![Docker](https://img.shields.io/badge/Deployment-Docker-blue)
![Tests](https://img.shields.io/badge/Tests-29%20Passed-brightgreen)
![CI](https://github.com/Ahadke/water-infrastructure-analytics/actions/workflows/ci.yml/badge.svg)

An end-to-end environmental data science and machine learning platform for streamflow forecasting, high-flow risk assessment, wastewater process monitoring, geospatial analytics, and operational optimization.

The project integrates data engineering, statistical modeling, predictive analytics, operations research, explainable machine learning, uncertainty quantification, and production-oriented MLOps into a unified decision-support platform for water infrastructure and environmental engineering.

---

## Key Achievements

| Achievement | Result |
|---|---:|
| Engineered hydrological records | 108,734 |
| US catchments analyzed | 30 |
| Historical hydrological coverage | 10 years |
| Streamflow forecasting horizons | 1, 3 and 7 days |
| Streamflow forecasting R² | **0.9448** |
| Nash–Sutcliffe Efficiency | **0.9448** |
| Kling–Gupta Efficiency | **0.9676** |
| Forecast RMSE reduction over persistence | **Up to 22.70%** |
| High-flow classification ROC-AUC | **0.9690** |
| High-flow classification PR-AUC | **0.7602** |
| High-flow event recall | **74.65%** |
| Probability calibration Brier Score reduction | **Up to 66.08%** |
| Prediction interval empirical coverage | **90.77%** |
| Simulated pumping cost reduction | **25.23%** |
| Simulated daily operating savings | **$128.65** |
| Automated local tests | **29/29 passed** |
| GitHub Actions CI | **Passed** |

Additional capabilities include interactive geospatial mapping, wastewater anomaly detection, SHAP explainability, dataset versioning, workflow orchestration, model drift monitoring, delayed-label performance estimation, conditional model retraining, and containerized API deployment.

---

## Interactive Dashboard

### Executive Overview

![Executive Overview](reports/screenshots/overview.png)

### Hydrological Forecasting and Risk Assessment

![Hydrological Forecasting](reports/screenshots/hydrology.png)

### Wastewater Operations

![Wastewater Operations](reports/screenshots/wastewater.png)

### Geospatial Intelligence

![Geospatial Intelligence](reports/screenshots/geospatial.png)

### Operational Optimization

![Operational Optimization](reports/screenshots/optimization.png)

### Model Performance and Explainability

![Model Analytics](reports/screenshots/model_analytics.png)

---

## Table of Contents

- [Business Problem](#business-problem)
- [Project Objectives](#project-objectives)
- [Experimental Results](#experimental-results)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Data Sources](#data-sources)
- [MLOps and Model Monitoring](#mlops-and-model-monitoring)
- [REST API](#rest-api)
- [Testing and Continuous Integration](#testing-and-continuous-integration)
- [Repository Structure](#repository-structure)
- [Installation and Execution](#installation-and-execution)
- [Industry Applications](#industry-applications)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Detailed Project Methodology](#detailed-project-methodology)

---

## Business Problem

Water utilities, wastewater treatment facilities, and environmental engineering organizations face operational challenges involving unpredictable hydrological conditions, process variability, inefficient resource utilization, and fragmented environmental information.

Key challenges include:

- Limited visibility into future streamflow conditions.
- Difficulty identifying elevated high-flow events before they occur.
- Delayed detection of abnormal wastewater treatment behavior.
- Inefficient pump scheduling under variable electricity tariffs.
- Regional differences in environmental conditions and model reliability.
- Insufficient understanding of prediction uncertainty.
- Declining model reliability as environmental conditions change.

Traditional monitoring systems primarily provide descriptive information. This project investigates how predictive modeling, statistical analysis, mathematical optimization, and model lifecycle management can support more proactive infrastructure planning and operational decision-making.

---

## Project Objectives

1. Forecast streamflow across multiple prediction horizons.
2. Identify elevated high-flow events using supervised classification.
3. Investigate wastewater influent and effluent forecasting.
4. Detect unusual wastewater treatment operating conditions.
5. Identify hydrological similarities across geographically distributed catchments.
6. Evaluate spatial variations in model performance.
7. Optimize simulated pump scheduling under operational constraints.
8. Explain model predictions using SHAP.
9. Quantify and calibrate predictive uncertainty.
10. Monitor model performance and distribution drift.
11. Implement reproducible, automated machine learning workflows.
12. Deliver analytical results through an interactive dashboard and REST API.

---

## Experimental Results

### 1. Streamflow Forecasting

Supervised machine learning models were trained to forecast streamflow at 1-day, 3-day, and 7-day horizons.

Performance was evaluated on chronological test datasets and compared against persistence baselines.

#### Forecasting Performance

| Horizon | Selected Model | Test Observations | Baseline RMSE | Model RMSE | RMSE Reduction |
|---|---|---:|---:|---:|---:|
| 1-Day | Tuned LightGBM | 14,806 | 7.9795 | 7.2021 | 9.74% |
| 3-Day | Random Forest | 14,748 | 12.9974 | 10.4309 | 19.75% |
| 7-Day | Random Forest | 14,632 | 16.4608 | 12.7243 | 22.70% |

#### Statistical and Hydrological Evaluation

| Horizon | MAE | NRMSE | R² | NSE | KGE |
|---|---:|---:|---:|---:|---:|
| 1-Day | 1.3645 | 0.9276 | 0.9448 | 0.9448 | 0.9676 |
| 3-Day | 2.5356 | 1.3504 | 0.8837 | 0.8837 | 0.8932 |
| 7-Day | 3.2325 | 1.6553 | 0.8270 | 0.8270 | 0.8421 |

#### Key Findings

- Machine learning models outperformed persistence across all three streamflow forecasting horizons.
- The 1-day LightGBM model achieved an R² of 0.9448.
- The 7-day Random Forest model achieved the largest relative RMSE reduction of 22.70%.
- Predictive performance decreased with increasing forecast horizon, reflecting greater forecasting uncertainty.

---

### 2. High-Flow Risk Classification

XGBoost classifiers were developed to identify elevated streamflow events across three forecasting horizons.

Class imbalance was addressed through model evaluation using discrimination, precision-recall, and threshold-dependent classification metrics.

#### Classification Performance

| Horizon | ROC-AUC | PR-AUC | F1 | Precision | Recall | Balanced Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| 1-Day | 0.9690 | 0.7602 | 0.6672 | 0.6032 | 0.7465 | 0.8635 |
| 3-Day | 0.8950 | 0.4335 | 0.3656 | 0.2652 | 0.5881 | 0.7621 |
| 7-Day | 0.8496 | 0.3630 | 0.3096 | 0.2253 | 0.4945 | 0.7144 |

#### Comparison Against Persistence

| Horizon | Baseline PR-AUC | XGBoost PR-AUC | Baseline Recall | XGBoost Recall |
|---|---:|---:|---:|---:|
| 1-Day | 0.5433 | 0.7602 | 0.7340 | 0.7465 |
| 3-Day | 0.2290 | 0.4335 | 0.4622 | 0.5881 |
| 7-Day | 0.1353 | 0.3630 | 0.3401 | 0.4945 |

#### Confusion Matrix Results

| Horizon | True Positives | True Negatives | False Positives | False Negatives |
|---|---:|---:|---:|---:|
| 1-Day | 421 | 13,965 | 277 | 143 |
| 3-Day | 327 | 13,286 | 906 | 229 |
| 7-Day | 269 | 13,163 | 925 | 275 |

#### Key Findings

- The 1-day classifier achieved 0.969 ROC-AUC and identified approximately 74.65% of elevated high-flow events.
- All three classifiers outperformed their corresponding persistence baselines in PR-AUC.
- Longer forecasting horizons exhibit reduced precision and increased false alarms.
- High-flow classifications indicate elevated streamflow conditions rather than confirmed flood inundation.

---

### 3. Wastewater Process Forecasting

Supervised machine learning models were evaluated for three wastewater forecasting tasks.

| Task | Selected Model | Test Observations | Baseline RMSE | Model RMSE | R² |
|---|---|---:|---:|---:|---:|
| Influent Flow | Tuned Random Forest | 38 | 4030.8251 | 5242.2023 | -4.5844 |
| Effluent BOD | LightGBM | 45 | 7.2049 | 11.9359 | -2.3255 |
| Effluent COD | Random Forest | 43 | 28.5119 | 33.9504 | -0.7466 |

#### Key Findings

The evaluated wastewater forecasting models did not outperform persistence baselines.

The limited number of effective test observations, missing data, and complex treatment process dynamics restrict the reliability of these predictive models.

These results are retained to demonstrate transparent baseline benchmarking and identify areas requiring additional data and model development.

---

### 4. Wastewater Anomaly Detection

Implemented an ensemble anomaly detection framework using:

- Isolation Forest.
- Principal Component Analysis reconstruction error.
- Statistical Z-score detection.
- Ensemble anomaly voting.
- Operational alert-level assignment.

The framework identifies potentially unusual treatment conditions and variables contributing to abnormal observations.

Unsupervised anomaly flags represent analytical indications requiring engineering validation rather than confirmed process failures or regulatory violations.

---

### 5. Probability Calibration

Sigmoid probability calibration was implemented to improve the reliability of high-flow classification probabilities.

Calibration was fitted on earlier historical observations and evaluated on a later holdout period.

| Horizon | Original Brier Score | Calibrated Brier Score | Reduction |
|---|---:|---:|---:|
| 1-Day | 0.0196 | 0.0095 | 51.53% |
| 3-Day | 0.0353 | 0.0137 | 61.19% |
| 7-Day | 0.0401 | 0.0136 | 66.08% |

#### Additional Calibration Metrics

| Horizon | Original ECE | Calibrated ECE | Original Log Loss | Calibrated Log Loss |
|---|---:|---:|---:|---:|
| 1-Day | 0.0493 | 0.0047 | 0.0809 | 0.0380 |
| 3-Day | 0.0993 | 0.0091 | 0.1474 | 0.0617 |
| 7-Day | 0.1130 | 0.0108 | 0.1670 | 0.0672 |

#### Key Findings

- Brier Scores decreased by approximately 51–66% across the three forecasting horizons.
- One-day expected calibration error decreased from 0.0493 to 0.0047.
- Probability calibration improved probabilistic reliability while preserving ROC-AUC on the corresponding holdout period.

Calibration results use a separate chronological holdout and should not be directly compared with the original full-period classification metrics.

---

### 6. Uncertainty Quantification and Conformal Prediction

LightGBM quantile regression was implemented to estimate:

- 5th percentile predictions.
- 50th percentile predictions.
- 95th percentile predictions.

Conformal calibration was subsequently applied using historical validation observations.

#### Prediction Interval Evaluation

| Method | Test Observations | Nominal Coverage | Empirical Coverage | Mean Width | Median Width | Winkler Score |
|---|---:|---:|---:|---:|---:|---:|
| Quantile Regression | 14,806 | 90% | 90.77% | 7.4777 | 0.3750 | 12.9219 |
| Conformalized Quantile Regression | 14,806 | 90% | 90.77% | 7.4777 | 0.3750 | 12.9219 |

#### Key Findings

- Both methods achieved 90.77% empirical coverage against a nominal 90% target.
- The original intervals did not require additional widening under the implemented conformal procedure.
- Coverage, interval width, and Winkler Score were evaluated jointly.
- Temporal and spatial dependence limits the applicability of conventional finite-sample conformal coverage guarantees.

---

### 7. Geospatial Analytics and Hydrological Clustering

Geospatial analysis integrates catchment boundaries, meteorological conditions, hydrological attributes, and model evaluation metrics.

K-Means clustering was evaluated using cluster counts from 2 to 8.

| Number of Clusters | Silhouette Score | Inertia |
|---:|---:|---:|
| 2 | 0.2594 | 215.9771 |
| 3 | 0.2809 | 165.0100 |
| 4 | 0.3157 | 128.9305 |
| 5 | **0.3174** | 106.4573 |
| 6 | 0.2993 | 90.7335 |
| 7 | 0.2945 | 78.5994 |
| 8 | 0.2958 | 68.1424 |

Five clusters achieved the highest silhouette score among the evaluated configurations.

The resulting clusters provide exploratory insights into hydrological similarities and regional differences, although the silhouette score indicates modest cluster separation.

#### Geospatial Capabilities

- Interactive catchment boundaries.
- Catchment-level hydrological characteristics.
- High-flow risk visualization.
- Regional forecasting performance.
- Regional classification performance.
- Model reliability assessment.
- Hydrological clustering.
- Spatial correlation analysis.

---

### 8. Operational Optimization

A forecast-driven pump scheduling simulation was developed using linear programming.

The objective is to minimize electricity expenditure while respecting physical and operational constraints.

#### Optimization Results

| Metric | Baseline Schedule | Optimized Schedule |
|---|---:|---:|
| Daily pumping volume | 9,653.64 m³ | 9,653.64 m³ |
| Daily energy consumption | 2,896.09 kWh | 2,896.09 kWh |
| Daily electricity cost | $509.86 | $381.21 |

**Simulated operating cost reduction: 25.23%**

**Simulated daily savings: $128.65**

#### Constraints

- Hourly inflow requirements.
- Maximum pump capacity.
- Storage capacity.
- Water mass balance.
- Non-negative pumping and storage volumes.
- Final storage requirements.

The optimization shifts pumping activity toward lower-cost tariff periods while maintaining the same daily pumping volume and energy consumption.

The results represent a simulated operational scenario, not measured savings from an operating treatment facility.

---

### 9. Explainable Machine Learning

SHAP was used to investigate the contribution of features to selected forecasting predictions.

Explainability analysis includes:

- Global feature importance.
- Feature contribution distributions.
- Individual prediction explanations.
- SHAP beeswarm plots.
- SHAP waterfall plots.

This supports interpretation of model behavior and investigation of potentially influential environmental variables.

---

### 10. Model Drift and Performance Monitoring

Model monitoring was evaluated using a historical replay of high-flow classification predictions.

| Monitoring Metric | Result |
|---|---:|
| Reference ROC-AUC | 0.9692 |
| Monitoring-period ROC-AUC | 0.9644 |
| Monitoring-period PR-AUC | 0.8327 |
| ROC-AUC decrease | 0.0048 |
| Maximum observed PSI | 20.2056 |
| Monitored variables with high drift | 16 |
| Distribution drift alert | Triggered |

Despite relatively stable ROC-AUC, the monitoring process detected substantial distribution changes in several variables.

Population Stability Index thresholds are used as operational monitoring heuristics. Seasonal hydrological changes may contribute to these alerts and therefore require domain-specific interpretation.

---

### 11. Champion–Challenger Model Evaluation

A candidate retraining workflow was implemented to investigate whether a new model could outperform the existing classifier.

| Metric | Existing Champion | New Challenger |
|---|---:|---:|
| ROC-AUC | 0.9599 | 0.9634 |
| PR-AUC | 0.5316 | 0.5250 |
| Recall | 0.5000 | 0.6538 |
| Precision | 0.5200 | 0.2394 |
| F1 | 0.5098 | 0.3505 |
| Brier Score | 0.0196 | 0.0277 |

- Challenger training observations: 103,806.
- Holdout evaluation observations: 3,728.

Although challenger recall improved, PR-AUC, precision, F1, and Brier Score deteriorated.

Under the defined promotion criteria, the existing champion should be retained.

This demonstrates controlled retraining and model governance rather than automatically deploying every newly trained model.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Engineering | PySpark, Pandas, NumPy |
| Data Storage | DuckDB, Parquet |
| Data Architecture | Bronze, Silver, Gold Medallion Architecture |
| Statistical Analysis | SciPy |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Time-Series Forecasting | Lag Features, Rolling Statistics, Persistence Baselines |
| Classification | XGBoost |
| Anomaly Detection | Isolation Forest, PCA, Z-Score |
| Unsupervised Learning | K-Means, PCA |
| Geospatial Analytics | GeoPandas, Folium, Shapely, MapTiler |
| Operations Research | Linear Programming, SciPy HiGHS |
| Explainable Machine Learning | SHAP |
| Uncertainty Quantification | Quantile Regression, Conformal Prediction |
| Probability Calibration | Logistic Regression, Sigmoid Calibration |
| Experiment Tracking | MLflow |
| Dataset Versioning | DVC |
| Pipeline Orchestration | Prefect |
| Drift Monitoring | Population Stability Index, NannyML |
| Infrastructure Monitoring | Prometheus, Grafana |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Plotly Dash, HTML, CSS |
| REST API | FastAPI, Uvicorn |
| Containerization | Docker, Docker Compose |
| Automated Testing | Pytest |
| Continuous Integration | GitHub Actions |
| Version Control | Git, GitHub |

---

## System Architecture

The platform is organized into five interconnected layers.

### 1. Data Engineering Layer

- Public environmental dataset acquisition.
- PySpark and Pandas-based ETL.
- Bronze, Silver, and Gold medallion architecture.
- Data cleaning and schema standardization.
- Missing-value assessment.
- Parquet-based analytical storage.
- DuckDB SQL integration.
- DVC feature dataset versioning.

### 2. Machine Learning Layer

- Statistical analysis and feature engineering.
- Chronological dataset partitioning.
- Supervised regression.
- Multi-horizon classification.
- Unsupervised anomaly detection.
- Hydrological clustering.
- Hyperparameter optimization.
- Baseline model benchmarking.
- SHAP explainability.
- Probability calibration.
- Quantile and conformal prediction.

### 3. Operations Research Layer

- Forecast-driven operational simulation.
- Linear programming.
- Pump capacity constraints.
- Storage capacity constraints.
- Water balance verification.
- Electricity tariff-based scheduling.

### 4. MLOps Layer

- MLflow experiment tracking.
- DVC dataset versioning.
- Prefect workflow orchestration.
- Feature and prediction drift monitoring.
- NannyML performance estimation.
- Conditional candidate retraining.
- Champion–challenger evaluation.
- Prometheus metric collection.
- Grafana performance monitoring.

### 5. Application and Deployment Layer

- Plotly Dash interactive analytics.
- FastAPI REST endpoints.
- Docker-based containerization.
- Automated Pytest validation.
- GitHub Actions CI.
- Automated container deployment testing.

---

## Data Sources

### CAMELS — Catchment Attributes and Meteorology for Large-sample Studies

A public hydrometeorological dataset covering 671 catchments across the contiguous United States.

The original dataset contains daily historical observations from 1980 to 2014.

This project analyzes a subset of 30 catchments from 2005 to 2014.

#### Engineered Dataset Statistics

| Attribute | Value |
|---|---:|
| Selected catchments | 30 |
| Engineered records | 108,734 |
| Dataset columns | 137 |
| Training records | 76,680 |
| Validation records | 16,166 |
| Test records | 15,888 |
| Start date | January 1, 2005 |
| End date | December 31, 2014 |

Dataset columns include identifiers, meteorological and hydrological features, engineered variables, and prediction targets.

#### Environmental Variables

- Streamflow.
- Precipitation.
- Minimum and maximum temperature.
- Solar radiation.
- Vapor pressure.
- Catchment area.
- Elevation.
- Soil characteristics.
- Geological characteristics.
- Vegetation attributes.
- Catchment boundaries.

**Source:** https://doi.org/10.5065/D6MW2F4D

**License:** Creative Commons Attribution 4.0 International.

### UCI Water Treatment Plant Dataset

A public dataset containing historical wastewater treatment plant measurements.

#### Engineered Dataset Statistics

| Attribute | Value |
|---|---:|
| Engineered records | 668 |
| Dataset columns | 152 |
| Training records | 467 |
| Validation records | 100 |
| Test records | 101 |
| Start date | January 1, 1990 |
| End date | October 30, 1991 |

The engineered record count includes date-indexed and transformed observations and does not necessarily represent the original number of independently measured samples.

#### Operational Variables

- Influent flow.
- Biochemical Oxygen Demand.
- Chemical Oxygen Demand.
- pH.
- Suspended solids.
- Electrical conductivity.
- Treatment process measurements.
- Effluent quality indicators.

**Source:** https://archive.ics.uci.edu/

---

## Model Evaluation Framework

### Regression Metrics

| Metric | Purpose |
|---|---|
| MAE | Average absolute forecasting error |
| RMSE | Forecasting error sensitive to large deviations |
| NRMSE | Normalized forecasting error |
| R² | Predictive explanatory performance |
| NSE | Hydrological forecasting efficiency |
| KGE | Combined correlation, variability and bias assessment |
| RMSE Improvement | Relative improvement against persistence |

### Classification Metrics

| Metric | Purpose |
|---|---|
| ROC-AUC | Classification discrimination |
| PR-AUC | Performance under class imbalance |
| Precision | Reliability of positive classifications |
| Recall | Proportion of positive observations identified |
| F1 | Balance between precision and recall |
| Balanced Accuracy | Class-balanced classification performance |
| Brier Score | Probabilistic prediction error |
| Log Loss | Probability-based classification loss |
| ECE | Expected calibration error |
| Confusion Matrix | False positives and false negatives |

### Uncertainty Metrics

- Empirical prediction interval coverage.
- Mean interval width.
- Median interval width.
- Normalized interval width.
- Quantile pinball loss.
- Winkler interval score.

### Clustering Metrics

- Silhouette Score.
- Within-cluster inertia.

### Model Monitoring Metrics

- Population Stability Index.
- Reference ROC-AUC.
- Monitoring-period ROC-AUC.
- Monitoring-period PR-AUC.
- ROC-AUC degradation.
- Distribution drift alerts.
- NannyML estimated performance.
- Conditional retraining status.

---

## MLOps and Model Monitoring

### MLflow Experiment Tracking

MLflow tracks experimental configurations, evaluation metrics, and analytical artifacts.

Logged workflows include:

- Streamflow forecasting.
- Wastewater forecasting.
- High-flow classification.
- Anomaly detection.
- Hydrological clustering.
- Pump scheduling optimization.
- Prediction uncertainty.
- Probability calibration.
- Distribution drift monitoring.
- Candidate model evaluation.

![MLflow Experiments](reports/screenshots/mlflow_experiments.png)

![MLflow Model Comparison](reports/screenshots/mlflow_model_comparison.png)

### DVC Dataset Versioning

DVC provides version control for the machine learning feature datasets.

Versioned datasets:

- `camels_features.parquet`
- `wastewater_features.parquet`

Large analytical datasets are stored locally, while DVC metadata is tracked in Git.

The configured DVC remote uses local storage rather than a paid cloud storage service.

### Prefect Workflow Orchestration

The Prefect monitoring workflow coordinates:

1. Input dataset validation.
2. Conformal prediction calibration.
3. Classification probability calibration.
4. Feature and prediction drift detection.
5. NannyML performance estimation.
6. Conditional candidate retraining.
7. Champion–challenger evaluation.
8. MLflow result and artifact logging.

![Prefect Pipeline](reports/screenshots/prefect_pipeline.png)

### NannyML Performance Monitoring

Confidence-Based Performance Estimation is used to estimate classification performance when actual outcome labels are temporarily unavailable.

The historical replay demonstrates delayed-label monitoring using:

- Estimated ROC-AUC.
- Estimated precision.
- Estimated recall.
- Estimated F1.
- Performance monitoring alerts.

### Prometheus

Prometheus collects numerical monitoring metrics from a custom Python metrics exporter.

Configured alerts include:

- Model distribution drift.
- Model performance degradation.
- Monitoring service unavailability.
- Stale monitoring results.

![Prometheus Monitoring](reports/screenshots/prometheus_targets.png)

### Grafana

The Grafana monitoring dashboard contains panels for:

- Current ROC-AUC.
- Reference ROC-AUC.
- Current PR-AUC.
- Maximum feature drift.
- Number of variables with high drift.
- ROC-AUC degradation.
- Distribution drift alert.
- NannyML alert.
- Retraining status.
- Monitoring availability.

![Grafana ML Monitoring](reports/screenshots/grafana_monitoring.png)

The exported Grafana dashboard configuration is available in:

`monitoring/grafana/dashboard.json`

### Model Governance

The retraining workflow follows a champion–challenger approach.

A distribution drift alert can trigger candidate model training.

Candidate models are evaluated against the existing model using a later chronological holdout.

A challenger is recommended for review only when its PR-AUC improves without reducing recall.

Automatic model promotion is disabled.

---

## REST API

The FastAPI application provides programmatic access to historical model predictions, risk scores, anomaly detection outputs, optimization results, and analytical reports.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/api/health` | Application health check |
| GET | `/api/forecasts` | Available forecasting tasks |
| GET | `/api/forecasts/{task}` | Forecasting predictions |
| GET | `/api/risk/{horizon}` | High-flow risk predictions |
| GET | `/api/wastewater/anomalies` | Wastewater anomaly results |
| GET | `/api/optimization` | Pump scheduling results |
| GET | `/api/uncertainty` | Prediction intervals |
| GET | `/api/metrics/forecasting` | Forecast evaluation metrics |
| GET | `/api/metrics/classification` | Classification evaluation metrics |
| GET | `/api/metrics/optimization` | Optimization metrics |
| GET | `/api/database/summary` | Analytical database statistics |

### Example Requests

```bash
curl "http://127.0.0.1:8000/api/forecasts/streamflow_7d?limit=10"
```

```bash
curl "http://127.0.0.1:8000/api/risk/1d?gauge_id=01543500&limit=10"
```

```bash
curl "http://127.0.0.1:8000/api/optimization"
```

### Swagger Documentation

Interactive API documentation is automatically generated by FastAPI.

Local API: http://127.0.0.1:8000/docs

Containerized API: http://127.0.0.1:8001/docs

![FastAPI Documentation](reports/screenshots/fastapi_swagger.png)

---

## Docker Deployment

Docker Compose provides a local multi-container deployment environment.

| Service | Function |
|---|---|
| FastAPI | Analytical REST API |
| Metrics Exporter | Exposes model monitoring statistics |
| Prometheus | Metrics collection and alert evaluation |
| Grafana | Monitoring and performance visualization |

The API accesses generated analytical datasets using read-only volume mounts.

Services are bound to localhost for local development and demonstration.

---

## Testing and Continuous Integration

### Automated Testing

The final local test suite recorded:

| Metric | Result |
|---|---:|
| Total tests | 29 |
| Passed | 29 |
| Failed | 0 |
| Errors | 0 |
| Skipped | 0 |

Tests cover selected aspects of:

- Data integrity.
- Chronological dataset separation.
- Prediction interval ordering.
- Conformal calibration calculations.
- Probability calibration metrics.
- Distribution drift calculations.
- Optimization constraints.
- Water mass balance.
- Operating cost comparison.
- API response validation.
- Invalid API requests.

### GitHub Actions

The continuous integration workflow automatically performs:

1. Repository checkout.
2. Python environment configuration.
3. Dependency installation.
4. Python syntax validation.
5. Automated CI unit testing.
6. Docker API image construction.
7. Temporary container deployment.
8. API health verification.
9. Docker diagnostic logging.
10. Container cleanup.

The GitHub Actions workflow completed successfully.

The CI workflow validates lightweight unit tests and temporary container deployment. Full data-dependent integration testing is performed locally.

![GitHub Actions CI](reports/screenshots/github_actions_ci.png)

---

## Repository Structure

```text
water-infrastructure-analytics/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── .dvc/
│
├── notebooks/
│   ├── Data understanding
│   ├── Data engineering
│   ├── Exploratory data analysis
│   ├── Statistical analysis
│   ├── Feature engineering
│   ├── Machine learning forecasting
│   ├── Classification and anomaly detection
│   ├── Geospatial analytics
│   └── Optimization and explainability
│
├── src/
├── config/
│
├── data/
│   ├── raw/
│   ├── bronze/
│   ├── silver/
│   └── gold/
│       ├── predictions/
│       ├── geospatial/
│       ├── optimization/
│       ├── uncertainty/
│       └── calibration/
│
├── models/
│
├── reports/
│   ├── figures/
│   ├── metrics/
│   ├── maps/
│   └── screenshots/
│
├── dashboard/
│   ├── __init__.py
│   ├── app.py
│   └── assets/
│       └── style.css
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── mlops/
│   ├── __init__.py
│   ├── calibration.py
│   ├── drift.py
│   ├── nanny_monitor.py
│   ├── retraining.py
│   ├── pipeline.py
│   └── exporter.py
│
├── monitoring/
│   ├── prometheus.yml
│   ├── alerts.yml
│   └── grafana/
│       ├── dashboard.json
│       └── datasources/
│           └── prometheus.yml
│
├── docker/
│   └── api.Dockerfile
│
├── tests/
│   ├── test_api.py
│   ├── test_mlops.py
│   └── test_phase9_pipeline.py
│
├── analytics_store.py
├── compose.yaml
├── requirements.txt
├── requirements-ci.txt
├── requirements-nanny.txt
├── .gitignore
└── README.md
```

The repository structure illustrates both tracked source code and locally generated analytical outputs. Large datasets, trained models, credentials, and local databases are excluded from Git.

---

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/Ahadke/water-infrastructure-analytics.git
cd water-infrastructure-analytics
```

### 2. Create a Python Environment

Python 3.11 is recommended.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

The dependency file captures the development environment. Platform-specific package adjustments may be required on different operating systems.

### 4. Configure NannyML Environment

NannyML uses a separate virtual environment to minimize dependency conflicts.

```bash
python -m venv .venv-nanny
.venv-nanny/bin/python -m pip install -r requirements-nanny.txt
```

### 5. Download Datasets

Download the CAMELS and UCI Water Treatment Plant datasets from their original sources.

Place extracted datasets in the corresponding `data/raw/` directories expected by the analytical notebooks.

### 6. Configure Geospatial Credentials

Create a local `.env` file for the MapTiler basemap integration.

```text
MAPTILER_API_KEY=your_api_key
```

Credentials must not be committed to GitHub.

### 7. Reproduce Analytical Outputs

Execute the notebooks sequentially to regenerate:

- Processed datasets.
- Machine learning features.
- Trained models.
- Historical predictions.
- Evaluation metrics.
- Geospatial maps.
- Optimization schedules.
- Prediction intervals.
- MLflow experiment results.

If an existing DVC dataset store is available and configured:

```bash
dvc pull
```

The project's original DVC remote is local. Cloning the GitHub repository alone does not provide access to the original local dataset storage.

### 8. Launch Interactive Dashboard

```bash
python -m dashboard.app
```

Open: http://127.0.0.1:8050

### 9. Launch REST API

In a separate terminal:

```bash
python -m uvicorn api.main:app --port 8000
```

Open: http://127.0.0.1:8000/docs

### 10. Launch MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Open: http://127.0.0.1:5001

### 11. Launch Prefect

In a separate terminal:

```bash
prefect server start
```

Configure the local Prefect connection:

```bash
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
```

Execute the monitoring pipeline:

```bash
python -m mlops.pipeline
```

For a manually requested candidate retraining run:

```bash
python -m mlops.pipeline --force-retrain
```

Open: http://127.0.0.1:4200

### 12. Launch Docker Infrastructure

Ensure Docker Desktop or a compatible Docker engine is running.

```bash
docker compose up -d --build
```

Verify running containers:

```bash
docker compose ps
```

### 13. Import Grafana Dashboard

Open Grafana and import the exported dashboard configuration:

```text
monitoring/grafana/dashboard.json
```

Select the configured Prometheus data source if prompted.

### 14. Execute Automated Tests

```bash
python -m pytest tests/ -v
```

Generate the test report:

```bash
python -m pytest tests/ --junitxml=reports/metrics/final_test_results.xml
```

---

## Application Addresses

| Application | Local Address |
|---|---|
| Plotly Dash | http://127.0.0.1:8050 |
| FastAPI | http://127.0.0.1:8000/docs |
| Containerized FastAPI | http://127.0.0.1:8001/docs |
| MLflow | http://127.0.0.1:5001 |
| Prefect | http://127.0.0.1:4200 |
| Prometheus | http://127.0.0.1:9090 |
| Prometheus Targets | http://127.0.0.1:9090/targets |
| Prometheus Alerts | http://127.0.0.1:9090/alerts |
| Grafana | http://127.0.0.1:3000 |

---

## Industry Applications

The project demonstrates analytical and engineering techniques relevant to:

- Water and wastewater utilities.
- Environmental engineering consulting.
- Hydrological risk assessment.
- Climate resilience planning.
- Infrastructure management.
- Environmental data management.
- Industrial process analytics.
- Operational optimization.
- Energy-efficient utility operations.
- SCADA and industrial IoT analytics.
- Predictive maintenance research.

The current implementation uses historical public datasets and simulated operations rather than live industrial telemetry.

---

## Limitations

- CAMELS observations have daily rather than hourly temporal resolution.
- High-flow classifications do not establish confirmed flood inundation.
- Hydrological forecasting performance varies across catchments.
- Wastewater forecasting models underperformed persistence baselines.
- Effective wastewater evaluation datasets were small.
- Unsupervised anomaly detections require engineering validation.
- Hydrological clusters exhibit modest separation.
- Conventional conformal prediction guarantees are limited by temporal and spatial dependence.
- Pump scheduling savings are based on simulated electricity tariffs and operational assumptions.
- Model monitoring uses historical replay rather than live production traffic.
- Feature drift may reflect expected hydrological seasonality.
- DVC storage is local rather than a shared cloud data repository.
- Deployment is local, with temporary automated deployment testing through CI.
- The platform is not designed for autonomous infrastructure control or emergency flood warnings.

---

## Future Improvements

### Data Engineering

- Integration with live USGS streamflow data.
- Real-time weather forecast ingestion.
- SCADA and industrial IoT integration.
- Cloud-based dataset storage and versioning.
- Scheduled end-to-end data ingestion pipelines.

### Machine Learning

- Physically informed hydrological models.
- Extreme event forecasting.
- Catchment-specific model selection.
- Spatial and temporal cross-validation.
- External wastewater treatment facility validation.
- Adaptive time-series conformal prediction.
- Seasonal and catchment-specific probability calibration.

### Operations Research

- Multi-pump scheduling.
- Hydraulic network modeling.
- Pump efficiency curve integration.
- Demand forecasting.
- Multi-objective operational optimization.

### MLOps and Deployment

- Persistent cloud deployment.
- Automated external alert notifications.
- Scheduled production monitoring.
- Model registry integration.
- Automated model rollback.
- Additional model promotion validation.
- API authentication and authorization.

---

## Detailed Project Methodology

### Phase 1 — Project Setup and Data Acquisition

- Established GitHub repository and modular project structure.
- Configured the Python development environment.
- Acquired CAMELS and UCI Water Treatment Plant datasets.
- Defined project objectives and analytical scope.
- Configured dependency management and Git version control.

### Phase 2 — Data Engineering and ETL

- Implemented Bronze, Silver, and Gold data architecture.
- Developed data ingestion and transformation workflows.
- Standardized environmental dataset schemas.
- Implemented missing-value handling and data quality validation.
- Processed datasets using PySpark and Pandas.
- Stored analytical datasets in Parquet.
- Integrated DuckDB for SQL-based analytics.

### Phase 3 — Exploratory Data Analysis

- Investigated historical streamflow distributions.
- Examined seasonal hydrological variability.
- Evaluated precipitation and runoff relationships.
- Investigated wastewater process variability.
- Detected missing-data patterns and operational outliers.
- Developed statistical visualizations.

### Phase 4 — Statistical Analysis

- Investigated environmental feature relationships.
- Conducted distribution analysis.
- Evaluated correlations and temporal dependence.
- Examined seasonal patterns.
- Investigated relationships between hydrological variables and operational conditions.

### Phase 5 — Feature Engineering

- Developed lag-based predictors.
- Generated rolling statistical features.
- Incorporated meteorological variables.
- Integrated static catchment characteristics.
- Constructed multiple forecast targets.
- Established chronological training, validation, and testing partitions.

### Phase 6 — Machine Learning Forecasting

- Evaluated supervised regression models.
- Developed 1-day, 3-day, and 7-day streamflow forecasts.
- Developed wastewater influent, BOD, and COD forecasting tasks.
- Performed hyperparameter optimization.
- Established persistence baselines.
- Evaluated performance using conventional and hydrological regression metrics.

### Phase 7 — Classification and Anomaly Detection

- Developed high-flow classification targets.
- Trained supervised high-flow classification models.
- Evaluated class-imbalanced prediction performance.
- Optimized classification decision thresholds.
- Implemented Isolation Forest anomaly detection.
- Developed PCA reconstruction-error analysis.
- Implemented statistical anomaly detection.
- Combined anomaly signals using ensemble voting.

### Phase 8 — Geospatial Analytics

- Integrated geographic catchment boundaries.
- Standardized geospatial coordinate systems.
- Investigated spatial distributions of hydrological characteristics.
- Developed K-Means hydrological clusters.
- Evaluated regional differences in model reliability.
- Created interactive catchment, risk, and performance maps.

### Phase 9 — Optimization, Explainability and Uncertainty

- Developed forecast-driven operational simulation.
- Implemented constrained linear programming for pump scheduling.
- Evaluated simulated electricity expenditure.
- Verified pump capacity and water balance constraints.
- Investigated model predictions using SHAP.
- Developed LightGBM quantile regression.
- Evaluated prediction interval coverage and width.
- Integrated MLflow experiment tracking.
- Developed automated analytical validation tests.

### Phase 10 — Interactive Dashboard and REST API

- Developed a centralized analytical data access layer.
- Implemented six interactive Plotly Dash modules.
- Integrated historical forecasts and classification predictions.
- Integrated wastewater anomaly detection.
- Embedded interactive geospatial maps.
- Visualized optimization and uncertainty results.
- Developed FastAPI REST endpoints.
- Implemented automated API integration tests.

### Phase 11 — Production-Oriented MLOps

- Versioned machine learning feature datasets using DVC.
- Implemented conformal prediction calibration.
- Implemented sigmoid probability calibration.
- Evaluated probability reliability using Brier Score, ECE, and Log Loss.
- Developed feature distribution drift monitoring using PSI.
- Implemented NannyML delayed-label performance estimation.
- Developed conditional candidate retraining.
- Implemented champion–challenger evaluation.
- Orchestrated monitoring workflows using Prefect.
- Logged analytical results and artifacts using MLflow.
- Developed a Prometheus metrics exporter.
- Configured automated monitoring alert rules.
- Developed Grafana model monitoring visualizations.
- Containerized the REST API using Docker.
- Implemented automated GitHub Actions CI and deployment testing.
- Validated project components using Pytest.

---

## Author

**Aayusha Hadke**

M.S. Computer Science  
University of California, Davis

Research and professional interests include Data Science, Machine Learning, Statistical Modeling, Predictive Analytics, Data Engineering, and MLOps.

- GitHub: https://github.com/Ahadke
- Portfolio: https://aayushahadke.com

---

## Acknowledgments

- CAMELS dataset contributors.
- NSF National Center for Atmospheric Research.
- United States Geological Survey.
- UCI Machine Learning Repository.
- Open-source scientific computing, machine learning, geospatial analytics, and MLOps communities.
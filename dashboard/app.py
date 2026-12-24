# Build the interactive water infrastructure analytics dashboard

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dash import Dash, html, dcc, Input, Output
from flask import send_from_directory, abort

from analytics_store import (
    MAPS,
    METRICS,
    load_forecast,
    load_risk,
    load_anomalies,
    load_optimization,
    load_uncertainty,
    load_metrics
)

app = Dash(__name__)
app.title = "Water & Wastewater Predictive Intelligence"

server = app.server

BLUE = "#176B87"
TEAL = "#159895"
RED = "#DC5252"
GRAY = "#94A3B8"

forecast_metrics = load_metrics("forecasting_test_results.csv")
classification_metrics = load_metrics("classification_test_results.csv")
optimization_metrics = load_metrics("optimization_summary.csv")

gauges = sorted(
    load_forecast("streamflow_1d")["gauge_id"]
    .dropna()
    .unique()
)


# Reusable dashboard components

def graph(fig):

    fig.update_layout(
        template="plotly_white",
        font_family="Arial",
        margin=dict(l=45, r=25, t=60, b=45),
        legend_title_text=""
    )

    return dcc.Graph(
        figure=fig,
        config={"displaylogo": False},
        className="chart"
    )


def kpi(title, value, subtitle=""):

    return html.Div([
        html.Div(title, className="kpi-title"),
        html.H2(value),
        html.P(subtitle)
    ], className="kpi-card")


def data_table(df, limit=20):

    df = df.head(limit).round(4).fillna("—")

    return html.Div(
        html.Table([
            html.Thead(
                html.Tr([
                    html.Th(column)
                    for column in df.columns
                ])
            ),
            html.Tbody([
                html.Tr([
                    html.Td(str(value))
                    for value in row
                ])
                for row in df.itertuples(
                    index=False, name=None
                )
            ])
        ]),
        className="table-container"
    )


def forecast_chart(df, title):

    df = df.sort_values("date")

    fig = px.line(
        df,
        x="date",
        y=["actual", "predicted", "baseline"],
        title=title,
        color_discrete_sequence=[BLUE, TEAL, GRAY],
        labels={
            "date": "Forecast origin date",
            "value": "Observed / predicted value"
        }
    )

    return graph(fig)


# Serve locally generated interactive maps

ALLOWED_MAPS = {
    "catchment_monitoring_map.html",
    "high_flow_risk_map.html",
    "model_performance_map.html"
}


@server.route("/local-maps/<filename>")
def serve_map(filename):

    if filename not in ALLOWED_MAPS:
        abort(404)

    return send_from_directory(str(MAPS), filename)


def map_panel(filename, title):

    if not (MAPS / filename).exists():
        return html.Div(
            f"{title}: Run Phase 8 to generate this map."
        )

    return html.Div([
        html.H3(title),
        html.Iframe(
            src=f"/local-maps/{filename}",
            style={
                "width": "100%",
                "height": "520px",
                "border": "none"
            }
        )
    ], className="chart")


# Executive overview

def overview_page():

    baseline_cost = optimization_metrics.loc[
        optimization_metrics["schedule"] == "Baseline",
        "cost_usd"
    ].iloc[0]

    optimal_cost = optimization_metrics.loc[
        optimization_metrics["schedule"] == "Optimized",
        "cost_usd"
    ].iloc[0]

    savings = 100 * (
        baseline_cost - optimal_cost
    ) / baseline_cost

    fig = px.bar(
        forecast_metrics,
        x="task",
        y="RMSE_improvement_pct",
        title="Forecast improvement over persistence",
        color_discrete_sequence=[BLUE]
    )

    fig.add_hline(y=0, line_dash="dash")

    return html.Div([

        html.H2("Executive Overview"),

        html.Div([
            kpi(
                "Evaluated catchments",
                len(gauges),
                "CAMELS dataset"
            ),
            kpi(
                "Forecasting tasks",
                len(forecast_metrics)
            ),
            kpi(
                "Classification tasks",
                len(classification_metrics)
            ),
            kpi(
                "Simulated cost reduction",
                f"{savings:.1f}%",
                "Pump scheduling scenario"
            )
        ], className="kpi-grid"),

        graph(fig),

        html.H3("Forecasting Model Results"),

        data_table(forecast_metrics),

        html.H3("High-Flow Classification Results"),

        data_table(classification_metrics)

    ])


# Streamflow forecasts and high-flow risk

def hydrology_page(gauge_id, horizon):

    forecast = load_forecast(
        f"streamflow_{horizon}"
    )

    forecast = forecast[
        forecast["gauge_id"] == gauge_id
    ].sort_values("date")

    risk = load_risk(horizon)

    risk = risk[
        risk["gauge_id"] == gauge_id
    ].sort_values("date")

    if forecast.empty:
        return html.P("No predictions available for this gauge.")

    recent = forecast.tail(365)

    risk_fig = px.line(
        risk.tail(365),
        x="date",
        y="risk_score",
        title="Predicted high-flow risk scores",
        color_discrete_sequence=[RED],
        labels={"date": "Forecast origin date"}
    )

    risk_fig.update_yaxes(range=[0, 1])

    confusion = pd.crosstab(
        risk["actual"],
        risk["predicted"]
    ).reindex(
        index=[0, 1],
        columns=[0, 1],
        fill_value=0
    )

    confusion_fig = px.imshow(
        confusion,
        x=["Normal", "High flow"],
        y=["Normal", "High flow"],
        text_auto=True,
        labels={
            "x": "Predicted",
            "y": "Actual"
        },
        title="High-flow confusion matrix",
        color_continuous_scale="Blues"
    )

    mae = (
        forecast["actual"] - forecast["predicted"]
    ).abs().mean()

    return html.Div([

        html.H2(f"Catchment {gauge_id}"),

        html.Div([
            kpi("Forecast horizon", horizon),
            kpi("Mean absolute error", f"{mae:.3f}"),
            kpi("Historical predictions", len(forecast)),
            kpi(
                "Observed high-flow events",
                int(risk["actual"].sum())
            )
        ], className="kpi-grid"),

        forecast_chart(
            recent,
            "Streamflow: actual vs predicted"
        ),

        graph(risk_fig),

        graph(confusion_fig),

        html.P(
            "High-flow events indicate elevated streamflow, "
            "not confirmed flooding."
        )

    ])


# Wastewater operation monitoring

def wastewater_page():

    influent = load_forecast("influent_flow_1d")
    bod = load_forecast("effluent_bod_1d")
    cod = load_forecast("effluent_cod_1d")

    anomalies = load_anomalies()

    if "split" in anomalies.columns:
        anomalies = anomalies[
            anomalies["split"] == "test"
        ]

    anomaly_fig = px.scatter(
        anomalies,
        x="date",
        y="isolation_score",
        color=anomalies["alert_level"].astype(str),
        title="Wastewater anomaly monitoring"
    )

    alert_counts = (
        anomalies["alert_level"]
        .value_counts()
        .rename_axis("alert_level")
        .reset_index(name="observations")
    )

    alert_fig = px.bar(
        alert_counts,
        x="alert_level",
        y="observations",
        title="Operational alert distribution",
        color="alert_level"
    )

    return html.Div([

        html.H2("Wastewater Operations"),

        html.Div([
            kpi(
                "Test observations",
                len(anomalies)
            ),
            kpi(
                "Flagged anomalies",
                int(anomalies["ensemble_anomaly"].sum())
            ),
            kpi("Forecasted variables", 3)
        ], className="kpi-grid"),

        forecast_chart(
            influent,
            "Influent flow forecasting"
        ),

        forecast_chart(
            bod,
            "Effluent BOD forecasting"
        ),

        forecast_chart(
            cod,
            "Effluent COD forecasting"
        ),

        graph(anomaly_fig),

        graph(alert_fig),

        html.H3("Recent Anomaly Records"),

        data_table(
            anomalies.sort_values(
                "date", ascending=False
            )[[
                "date",
                "most_unusual_variable",
                "anomaly_votes",
                "ensemble_anomaly",
                "alert_level"
            ]]
        )

    ])


# Geospatial analytics

def geospatial_page():

    return html.Div([

        html.H2("Geospatial Intelligence"),

        map_panel(
            "catchment_monitoring_map.html",
            "Catchment Monitoring"
        ),

        map_panel(
            "high_flow_risk_map.html",
            "Historical High-Flow Risk"
        ),

        map_panel(
            "model_performance_map.html",
            "Regional Model Performance"
        ),

        html.H3("Hydrological Cluster Performance"),

        data_table(
            load_metrics("gis_cluster_performance.csv")
        )

    ])


# Pump scheduling and operational optimization

def optimization_page():

    schedule = load_optimization()

    pumping_fig = px.line(
        schedule,
        x="hour",
        y=[
            "inflow_m3",
            "baseline_pumping_m3",
            "optimized_pumping_m3"
        ],
        title="Baseline vs optimized pumping schedule"
    )

    storage_fig = px.line(
        schedule,
        x="hour",
        y="optimized_storage_m3",
        title="Optimized storage volume",
        color_discrete_sequence=[TEAL]
    )

    tariff_fig = px.bar(
        schedule,
        x="hour",
        y="electricity_price",
        title="Simulated hourly electricity tariffs",
        color_discrete_sequence=[BLUE]
    )

    cost_fig = px.bar(
        optimization_metrics,
        x="schedule",
        y="cost_usd",
        title="Daily operating cost comparison",
        color="schedule",
        text_auto=".2f"
    )

    return html.Div([

        html.H2("Operational Optimization"),

        html.P(
            "Experimental pump scheduling simulation "
            "using forecast-driven inflow assumptions."
        ),

        graph(pumping_fig),

        html.Div([
            graph(storage_fig),
            graph(tariff_fig)
        ], className="two-column"),

        graph(cost_fig),

        data_table(optimization_metrics)

    ])


# Model explainability and uncertainty

def model_page(gauge_id):

    uncertainty = load_uncertainty()

    uncertainty = uncertainty[
        uncertainty["gauge_id"] == gauge_id
    ].sort_values("date").tail(180)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=uncertainty["date"],
        y=uncertainty["upper_95"],
        line=dict(width=0),
        showlegend=False
    ))

    fig.add_trace(go.Scatter(
        x=uncertainty["date"],
        y=uncertainty["lower_05"],
        fill="tonexty",
        fillcolor="rgba(23,107,135,0.18)",
        line=dict(width=0),
        name="90% nominal prediction interval"
    ))

    fig.add_trace(go.Scatter(
        x=uncertainty["date"],
        y=uncertainty["actual"],
        name="Actual",
        line=dict(color=BLUE)
    ))

    fig.add_trace(go.Scatter(
        x=uncertainty["date"],
        y=uncertainty["median_50"],
        name="Median prediction",
        line=dict(color=TEAL)
    ))

    fig.update_layout(
        title=f"Streamflow prediction uncertainty: {gauge_id}",
        xaxis_title="Forecast origin date"
    )

    components = [

        html.H2("Model Performance & Explainability"),

        graph(fig),

        html.H3("Prediction Interval Evaluation"),

        data_table(
            load_metrics("uncertainty_evaluation.csv")
        )

    ]

    for path in sorted(
        METRICS.glob("shap_*_importance.csv")
    ):

        importance = pd.read_csv(path)

        importance = importance.nlargest(
            15, "mean_absolute_shap"
        ).sort_values("mean_absolute_shap")

        shap_fig = px.bar(
            importance,
            x="mean_absolute_shap",
            y="feature",
            orientation="h",
            title=path.stem.replace("_", " ").title(),
            color_discrete_sequence=[TEAL]
        )

        components.append(graph(shap_fig))

    return html.Div(components)


# Main dashboard layout

app.layout = html.Div([

    html.Header([

        html.H1("Water & Wastewater Predictive Intelligence"),

        html.P(
            "Forecasting • Risk Analytics • GIS "
            "• Operational Optimization"
        )

    ], className="header"),

    dcc.Tabs(
        id="page",
        value="overview",
        children=[
            dcc.Tab(
                label="Overview",
                value="overview"
            ),
            dcc.Tab(
                label="Hydrology",
                value="hydrology"
            ),
            dcc.Tab(
                label="Wastewater",
                value="wastewater"
            ),
            dcc.Tab(
                label="Geospatial",
                value="geospatial"
            ),
            dcc.Tab(
                label="Optimization",
                value="optimization"
            ),
            dcc.Tab(
                label="Model Analytics",
                value="models"
            )
        ]
    ),

    html.Div([

        html.Div([
            html.Label("Select catchment"),
            dcc.Dropdown(
                id="gauge",
                options=[
                    {"label": gauge, "value": gauge}
                    for gauge in gauges
                ],
                value=gauges[0],
                clearable=False
            )
        ]),

        html.Div([
            html.Label("Forecast horizon"),
            dcc.Dropdown(
                id="horizon",
                options=[
                    {"label": "1 day", "value": "1d"},
                    {"label": "3 days", "value": "3d"},
                    {"label": "7 days", "value": "7d"}
                ],
                value="1d",
                clearable=False
            )
        ])

    ], id="filters", className="filters"),

    html.Main(id="page-content"),

    html.Footer(
        "CAMELS & UCI Water Treatment Plant datasets | "
        "Historical evaluation and simulated optimization"
    )

], className="container")


# Dashboard navigation and filtering

@app.callback(
    Output("page-content", "children"),
    Output("filters", "style"),
    Input("page", "value"),
    Input("gauge", "value"),
    Input("horizon", "value")
)
def render_page(page, gauge_id, horizon):

    hidden = {"display": "none"}
    visible = {"display": "grid"}

    if page == "hydrology":
        return hydrology_page(
            gauge_id, horizon
        ), visible

    if page == "wastewater":
        return wastewater_page(), hidden

    if page == "geospatial":
        return geospatial_page(), hidden

    if page == "optimization":
        return optimization_page(), hidden

    if page == "models":
        return model_page(gauge_id), visible

    return overview_page(), hidden


if __name__ == "__main__":
    app.run(
        debug=False,
        host="127.0.0.1",
        port=8050
    )
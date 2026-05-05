from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


# Main project paths. The app reads CSV files from the data folder.
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"


def mean_absolute_percentage_error(actual, predicted):
    """Calculate MAPE while avoiding division by zero."""
    actual = np.array(actual)
    predicted = np.array(predicted)
    non_zero_mask = actual != 0
    if not non_zero_mask.any():
        return np.nan
    return np.mean(
        np.abs((actual[non_zero_mask] - predicted[non_zero_mask]) / actual[non_zero_mask])
    ) * 100


def add_time_features(df):
    """Create numeric time features used by Linear Regression."""
    df = df.copy()
    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["time_index"] = range(len(df))
    return df


def list_dataset_files():
    """Return every CSV dataset available inside the data folder."""
    return sorted(path for path in DATA_DIR.glob("*.csv"))


def validate_raw_dataset(raw_df):
    """Check whether a raw uploaded or stored dataset can be used."""
    issues = []
    required_columns = {"Date", "Sales"}

    # The app intentionally expects a clean Date/Sales format.
    missing_columns = required_columns - set(raw_df.columns)
    if missing_columns:
        issues.append(f"Missing required columns: {', '.join(sorted(missing_columns))}.")
        return issues

    # Check how many rows can be converted into valid dates and numeric sales.
    valid_dates = pd.to_datetime(raw_df["Date"], errors="coerce").notna().sum()
    valid_sales = pd.to_numeric(raw_df["Sales"], errors="coerce").notna().sum()

    if valid_dates < 3:
        issues.append("Date column must contain at least 3 valid dates.")
    if valid_sales < 3:
        issues.append("Sales column must contain at least 3 valid numeric values.")

    return issues


def prepare_data(raw_df):
    """Clean a raw Date/Sales dataframe and add forecasting features."""
    validation_issues = validate_raw_dataset(raw_df)
    if validation_issues:
        raise ValueError(" ".join(validation_issues))

    df = raw_df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
    df = df.dropna(subset=["Date", "Sales"])
    df = df.sort_values("Date")
    df["Sales"] = df["Sales"].interpolate().ffill().bfill()
    return add_time_features(df)


@st.cache_data
def load_data(dataset_path):
    """Load a Date/Sales CSV file and prepare it for forecasting."""
    raw_df = pd.read_csv(dataset_path)
    return prepare_data(raw_df)

@st.cache_data
def read_uploaded_csv(uploaded_file):
    """Read an uploaded CSV file."""
    return pd.read_csv(uploaded_file)


def train_test_split_time_series(df, test_size):
    """Split data without shuffling because time order matters."""
    test_size = min(test_size, max(1, len(df) - 2))
    train_df = df.iloc[:-test_size].copy()
    test_df = df.iloc[-test_size:].copy()
    return train_df, test_df


def forecast_linear_regression(df, periods):
    """Create a future forecast with Linear Regression."""
    features = ["time_index", "year", "month"]
    model = LinearRegression()

    # Log transform keeps predictions positive after converting back.
    model.fit(df[features], np.log1p(df["Sales"]))

    future_dates = pd.date_range(
        start=df["Date"].max() + pd.offsets.MonthBegin(1),
        periods=periods,
        freq="MS",
    )
    future_df = pd.DataFrame({"Date": future_dates})
    future_df = add_time_features_for_future(future_df, start_index=len(df))
    future_df["Linear Regression"] = np.expm1(model.predict(future_df[features]))

    result = future_df[["Date", "Linear Regression"]].copy()
    result["Linear Regression"] = result["Linear Regression"].round(2)
    return result


def evaluate_linear_regression(df, test_size):
    """Backtest Linear Regression on the most recent historical months."""
    train_df, test_df = train_test_split_time_series(df, test_size)
    features = ["time_index", "year", "month"]

    model = LinearRegression()
    model.fit(train_df[features], np.log1p(train_df["Sales"]))
    predictions = np.expm1(model.predict(test_df[features]))

    backtest_df = pd.DataFrame(
        {
            "Date": test_df["Date"],
            "Actual Sales": test_df["Sales"],
            "Linear Regression": predictions,
        }
    )
    metrics = calculate_metrics(test_df["Sales"], predictions, "Linear Regression")
    return backtest_df.round(2), metrics


def forecast_prophet(df, periods):
    """Create a future forecast with Prophet."""
    from prophet import Prophet

    prophet_df = df[["Date", "Sales"]].rename(columns={"Date": "ds", "Sales": "y"})
    model = Prophet(yearly_seasonality=True)
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=periods, freq="MS")
    forecast = model.predict(future)
    future_forecast = forecast.tail(periods).copy()

    result = future_forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    result.columns = [
        "Date",
        "Prophet",
        "Prophet Lower Estimate",
        "Prophet Upper Estimate",
    ]
    for column in ["Prophet", "Prophet Lower Estimate", "Prophet Upper Estimate"]:
        result[column] = result[column].round(2)
    return result


def evaluate_prophet(df, test_size):
    """Backtest Prophet on the most recent historical months."""
    from prophet import Prophet

    train_df, test_df = train_test_split_time_series(df, test_size)
    prophet_train = train_df[["Date", "Sales"]].rename(
        columns={"Date": "ds", "Sales": "y"}
    )

    model = Prophet(yearly_seasonality=True)
    model.fit(prophet_train)

    future = test_df[["Date"]].rename(columns={"Date": "ds"})
    forecast = model.predict(future)
    predictions = forecast["yhat"].values

    backtest_df = pd.DataFrame(
        {
            "Date": test_df["Date"],
            "Actual Sales": test_df["Sales"],
            "Prophet": predictions,
        }
    )
    metrics = calculate_metrics(test_df["Sales"], predictions, "Prophet")
    return backtest_df.round(2), metrics


def add_time_features_for_future(future_df, start_index):
    """Add year, month, and time_index to future rows."""
    future_df = future_df.copy()
    future_df["year"] = future_df["Date"].dt.year
    future_df["month"] = future_df["Date"].dt.month
    future_df["time_index"] = range(start_index, start_index + len(future_df))
    return future_df


def calculate_metrics(actual, predicted, model_name):
    """Return MAE, RMSE, and MAPE for a model."""
    return {
        "Model": model_name,
        "MAE": round(mean_absolute_error(actual, predicted), 2),
        "RMSE": round(sqrt(mean_squared_error(actual, predicted)), 2),
        "MAPE": round(mean_absolute_percentage_error(actual, predicted), 2),
    }


def build_seasonality_table(df):
    """Calculate average sales for each month of the year."""
    seasonality = (
        df.groupby("month", as_index=False)["Sales"]
        .mean()
        .rename(columns={"Sales": "Average Sales"})
    )
    seasonality["Month Name"] = pd.to_datetime(
        seasonality["month"], format="%m"
    ).dt.month_name()
    return seasonality[["month", "Month Name", "Average Sales"]].round(2)


def build_data_quality_report(raw_df, clean_df):
    """Summarize dataset quality for business and technical review."""
    duplicate_dates = clean_df["Date"].duplicated().sum()
    missing_values = raw_df[["Date", "Sales"]].isna().sum().to_dict()
    invalid_dates = pd.to_datetime(raw_df["Date"], errors="coerce").isna().sum()
    invalid_sales = pd.to_numeric(raw_df["Sales"], errors="coerce").isna().sum()

    return pd.DataFrame(
        [
            {"Check": "Rows in original dataset", "Value": len(raw_df)},
            {"Check": "Rows after cleaning", "Value": len(clean_df)},
            {"Check": "Missing Date values", "Value": int(missing_values.get("Date", 0))},
            {"Check": "Missing Sales values", "Value": int(missing_values.get("Sales", 0))},
            {"Check": "Invalid Date values", "Value": int(invalid_dates)},
            {"Check": "Invalid Sales values", "Value": int(invalid_sales)},
            {"Check": "Duplicate dates after cleaning", "Value": int(duplicate_dates)},
            {"Check": "Start date", "Value": clean_df["Date"].min().strftime("%Y-%m-%d")},
            {"Check": "End date", "Value": clean_df["Date"].max().strftime("%Y-%m-%d")},
            {"Check": "Highest sales", "Value": round(clean_df["Sales"].max(), 2)},
            {"Check": "Lowest sales", "Value": round(clean_df["Sales"].min(), 2)},
        ]
    )


def build_business_insights(df, comparison_df):
    """Create simple business-friendly insights from the dataset and forecast."""
    latest_sales = df["Sales"].iloc[-1]
    previous_sales = df["Sales"].iloc[-2]
    month_change = ((latest_sales - previous_sales) / previous_sales) * 100

    highest_row = df.loc[df["Sales"].idxmax()]
    lowest_row = df.loc[df["Sales"].idxmin()]
    future_average = comparison_df.drop(columns=["Date"]).mean(numeric_only=True).mean()

    insights = [
        f"Latest month sales were {latest_sales:,.0f}.",
        f"Sales changed by {month_change:.1f}% compared with the previous month.",
        f"Highest historical sales were {highest_row['Sales']:,.0f} in {highest_row['Date'].strftime('%B %Y')}.",
        f"Lowest historical sales were {lowest_row['Sales']:,.0f} in {lowest_row['Date'].strftime('%B %Y')}.",
        f"The average predicted sales across the forecast period are about {future_average:,.0f}.",
    ]

    if len(df) >= 13:
        year_ago_sales = df["Sales"].iloc[-13]
        year_change = ((latest_sales - year_ago_sales) / year_ago_sales) * 100
        insights.insert(
            2,
            f"Sales changed by {year_change:.1f}% compared with the same month last year.",
        )

    return insights


def build_full_report(
    dataset_label,
    quality_df,
    metrics_df,
    comparison_df,
    seasonality_df,
    insights,
):
    """Create one downloadable text report with all important project outputs."""
    sections = [
        "Retail Sales Forecasting Report",
        f"Dataset: {dataset_label}",
        "",
        "Data Quality",
        quality_df.to_string(index=False),
        "",
        "Model Accuracy",
        metrics_df.to_string(index=False),
        "",
        "Forecast",
        comparison_df.to_string(index=False),
        "",
        "Seasonality",
        seasonality_df.to_string(index=False),
        "",
        "Business Insights",
    ]
    sections.extend(f"- {insight}" for insight in insights)
    return "\n".join(sections)


def make_forecast_chart(df, comparison_df):
    """Build the main previous-sales and predicted-sales chart."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Sales"],
            mode="lines+markers",
            name="Previous Sales",
        )
    )

    for column in comparison_df.columns:
        if column != "Date" and "Estimate" not in column:
            fig.add_trace(
                go.Scatter(
                    x=comparison_df["Date"],
                    y=comparison_df[column],
                    mode="lines+markers",
                    name=column,
                    line={"dash": "dash"},
                )
            )

    if {
        "Prophet Lower Estimate",
        "Prophet Upper Estimate",
    }.issubset(comparison_df.columns):
        fig.add_trace(
            go.Scatter(
                x=comparison_df["Date"],
                y=comparison_df["Prophet Upper Estimate"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=comparison_df["Date"],
                y=comparison_df["Prophet Lower Estimate"],
                mode="lines",
                fill="tonexty",
                name="Prophet Estimate Range",
                line={"width": 0},
            )
        )

    fig.update_layout(
        title="Previous Sales and Forecasted Sales",
        xaxis_title="Date",
        yaxis_title="Sales",
        hovermode="x unified",
    )
    return fig


def make_backtest_chart(backtest_df):
    """Build a chart comparing actual historical sales against model predictions."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=backtest_df["Date"],
            y=backtest_df["Actual Sales"],
            mode="lines+markers",
            name="Actual Sales",
        )
    )

    for column in backtest_df.columns:
        if column not in ["Date", "Actual Sales"]:
            fig.add_trace(
                go.Scatter(
                    x=backtest_df["Date"],
                    y=backtest_df[column],
                    mode="lines+markers",
                    name=column,
                    line={"dash": "dash"},
                )
            )

    fig.update_layout(
        title="Backtest: Actual Sales vs Model Predictions",
        xaxis_title="Date",
        yaxis_title="Sales",
        hovermode="x unified",
    )
    return fig


st.set_page_config(page_title="Retail Sales Forecasting", layout="wide")

st.title("Retail Sales Forecasting Dashboard")
st.write("Compare forecasting models, review accuracy, and download predictions.")

dataset_files = list_dataset_files()
if not dataset_files:
    st.error("No CSV datasets found in the data folder.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    dataset_name = st.selectbox("Dataset from folder", [path.name for path in dataset_files])
    forecast_months = st.slider("Months to forecast", min_value=1, max_value=12, value=3)
    test_months = st.slider("Months for backtest", min_value=3, max_value=12, value=6)

selected_dataset = next(path for path in dataset_files if path.name == dataset_name)

try:
    if uploaded_file is not None:
        raw_df = read_uploaded_csv(uploaded_file)
        validation_issues = validate_raw_dataset(raw_df)
        if validation_issues:
            st.error("Uploaded CSV cannot be used yet:")
            for issue in validation_issues:
                st.write(f"- {issue}")
            st.info("Please upload a CSV with columns named Date and Sales.")
            st.stop()
        df = prepare_data(raw_df)
        dataset_label = uploaded_file.name
    else:
        raw_df = pd.read_csv(selected_dataset)
        df = load_data(selected_dataset)
        dataset_label = dataset_name
except Exception as error:
    st.error(f"Could not load dataset: {error}")
    st.stop()

if len(df) <= test_months + 2:
    st.error("Dataset needs more rows for forecasting and model evaluation.")
    st.stop()

linear_forecast = forecast_linear_regression(df, forecast_months)
linear_backtest, linear_metrics = evaluate_linear_regression(df, test_months)

prophet_forecast = None
prophet_backtest = None
prophet_metrics = None
prophet_error = None

with st.spinner("Training Prophet model..."):
    try:
        prophet_forecast = forecast_prophet(df, forecast_months)
        prophet_backtest, prophet_metrics = evaluate_prophet(df, test_months)
    except Exception as error:
        prophet_error = error

comparison_df = linear_forecast.copy()
if prophet_forecast is not None:
    comparison_df = comparison_df.merge(prophet_forecast, on="Date", how="left")

backtest_df = linear_backtest.copy()
if prophet_backtest is not None:
    backtest_df = backtest_df.merge(
        prophet_backtest[["Date", "Prophet"]], on="Date", how="left"
    )

metrics_rows = [linear_metrics]
if prophet_metrics is not None:
    metrics_rows.append(prophet_metrics)
metrics_df = pd.DataFrame(metrics_rows)

if prophet_error is not None:
    st.warning(f"Prophet could not run, so only Linear Regression is shown: {prophet_error}")

latest_sales = df["Sales"].iloc[-1]
forecast_average = comparison_df.drop(columns=["Date"]).mean(numeric_only=True).mean()
best_metric_row = metrics_df.sort_values("RMSE").iloc[0]
quality_df = build_data_quality_report(raw_df, df)
seasonality_df = build_seasonality_table(df)
insights = build_business_insights(df, comparison_df)
full_report = build_full_report(
    dataset_label,
    quality_df,
    metrics_df,
    comparison_df,
    seasonality_df,
    insights,
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Monthly Records", len(df))
col2.metric("Latest Sales", f"{latest_sales:,.0f}")
col3.metric("Avg Forecast", f"{forecast_average:,.0f}")
col4.metric("Best RMSE Model", best_metric_row["Model"])

overview_tab, forecast_tab, comparison_tab, dataset_tab, quality_tab, insights_tab = st.tabs(
    ["Overview", "Forecast", "Model Comparison", "Dataset", "Data Quality", "Insights"]
)

with overview_tab:
    st.plotly_chart(make_forecast_chart(df, comparison_df), use_container_width=True)

with forecast_tab:
    st.subheader("Forecast Table")
    st.dataframe(comparison_df, use_container_width=True)

    forecast_csv = comparison_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Forecast CSV",
        data=forecast_csv,
        file_name="sales_forecast.csv",
        mime="text/csv",
    )

    st.download_button(
        label="Download Full Report",
        data=full_report.encode("utf-8"),
        file_name="sales_forecasting_report.txt",
        mime="text/plain",
    )

with comparison_tab:
    st.subheader("Model Accuracy")
    st.dataframe(metrics_df, use_container_width=True)
    st.plotly_chart(make_backtest_chart(backtest_df), use_container_width=True)

    st.subheader("Backtest Table")
    st.dataframe(backtest_df, use_container_width=True)

with dataset_tab:
    st.subheader("Previous Sales")
    st.dataframe(df[["Date", "Sales"]], use_container_width=True)

    st.subheader("Average Sales By Month")
    seasonality_fig = go.Figure(
        go.Bar(x=seasonality_df["Month Name"], y=seasonality_df["Average Sales"])
    )
    seasonality_fig.update_layout(
        title="Seasonality: Average Sales By Month",
        xaxis_title="Month",
        yaxis_title="Average Sales",
    )
    st.plotly_chart(seasonality_fig, use_container_width=True)
    st.dataframe(seasonality_df, use_container_width=True)

with quality_tab:
    st.subheader("Data Quality Report")
    st.dataframe(quality_df, use_container_width=True)

    st.subheader("Validation Rules")
    st.write("- Dataset must contain `Date` and `Sales` columns.")
    st.write("- `Date` must contain valid date values.")
    st.write("- `Sales` must contain valid numeric values.")
    st.write("- At least 3 valid rows are required, but more data gives better forecasts.")

with insights_tab:
    st.subheader("Business Insights")
    for insight in insights:
        st.write(f"- {insight}")

    st.subheader("How To Read The Models")
    st.write(
        "- Linear Regression is the simple baseline. It uses time order, year, and month."
    )
    st.write(
        "- Prophet is the time-series model. It learns trend and seasonality and shows an estimate range."
    )
    st.write(
        "- Different models can show slightly different predictions because they learn patterns differently."
    )

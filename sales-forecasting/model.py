from math import sqrt
from pathlib import Path
import sys

import matplotlib

# Matplotlib normally tries to open a desktop window.
# Agg lets us save charts directly into the outputs folder instead.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


# Project paths used by the training script.
ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "retail_sales.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"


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
    """Create helper columns used by the Linear Regression model."""
    df = df.copy()
    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["time_index"] = range(len(df))
    return df


def load_sales_data(path=DATA_PATH):
    """Load a simple Date/Sales dataset and clean it."""
    df = pd.read_csv(path)

    # The project expects this beginner-friendly format.
    if not {"Date", "Sales"}.issubset(df.columns):
        raise ValueError("Dataset must contain Date and Sales columns.")

    # Convert text values into usable date and number types.
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")

    # Remove invalid rows and keep the time order correct.
    df = df.dropna(subset=["Date", "Sales"])
    df = df.sort_values("Date")

    # Fill missing sales values if any remain after cleaning.
    df["Sales"] = df["Sales"].interpolate().ffill().bfill()

    return add_time_features(df)


def split_for_backtest(df, test_months=6):
    """Use older months for training and recent months for testing."""
    test_months = min(test_months, max(1, len(df) - 2))
    train_df = df.iloc[:-test_months].copy()
    test_df = df.iloc[-test_months:].copy()
    return train_df, test_df


def calculate_metrics(actual, predicted, model_name):
    """Return model accuracy numbers."""
    return {
        "Model": model_name,
        "MAE": round(mean_absolute_error(actual, predicted), 2),
        "RMSE": round(sqrt(mean_squared_error(actual, predicted)), 2),
        "MAPE": round(mean_absolute_percentage_error(actual, predicted), 2),
    }


def plot_sales_history(df):
    """Save a chart of previous sales."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.plot(df["Date"], df["Sales"], marker="o")
    plt.title("Historical Retail Sales")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sales_history.png")
    plt.close()


def train_linear_regression(df, periods=3, test_months=6):
    """Train Linear Regression, evaluate it, and save future forecasts."""
    train_df, test_df = split_for_backtest(df, test_months)
    features = ["time_index", "year", "month"]

    model = LinearRegression()
    model.fit(train_df[features], np.log1p(train_df["Sales"]))

    test_predictions = np.expm1(model.predict(test_df[features]))
    metrics = calculate_metrics(test_df["Sales"], test_predictions, "Linear Regression")

    future_dates = pd.date_range(
        start=df["Date"].max() + pd.offsets.MonthBegin(1),
        periods=periods,
        freq="MS",
    )
    future_df = pd.DataFrame({"Date": future_dates})
    future_df["year"] = future_df["Date"].dt.year
    future_df["month"] = future_df["Date"].dt.month
    future_df["time_index"] = range(len(df), len(df) + periods)
    future_df["Predicted Sales"] = np.expm1(model.predict(future_df[features]))

    output_df = future_df[["Date", "Predicted Sales"]].copy()
    output_df["Predicted Sales"] = output_df["Predicted Sales"].round(2)
    output_df.to_csv(OUTPUT_DIR / "forecast_linear_regression.csv", index=False)

    return output_df, metrics


def train_prophet(df, periods=3, test_months=6):
    """Train Prophet, evaluate it, and save future forecasts."""
    from prophet import Prophet

    train_df, test_df = split_for_backtest(df, test_months)
    prophet_train = train_df[["Date", "Sales"]].rename(
        columns={"Date": "ds", "Sales": "y"}
    )

    evaluation_model = Prophet(yearly_seasonality=True)
    evaluation_model.fit(prophet_train)
    test_future = test_df[["Date"]].rename(columns={"Date": "ds"})
    test_forecast = evaluation_model.predict(test_future)
    metrics = calculate_metrics(test_df["Sales"], test_forecast["yhat"], "Prophet")

    full_prophet_df = df[["Date", "Sales"]].rename(columns={"Date": "ds", "Sales": "y"})
    model = Prophet(yearly_seasonality=True)
    model.fit(full_prophet_df)

    future = model.make_future_dataframe(periods=periods, freq="MS")
    forecast = model.predict(future)
    output_df = forecast.tail(periods)[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    output_df.columns = [
        "Date",
        "Predicted Sales",
        "Lower Estimate",
        "Upper Estimate",
    ]
    for column in ["Predicted Sales", "Lower Estimate", "Upper Estimate"]:
        output_df[column] = output_df[column].round(2)
    output_df.to_csv(OUTPUT_DIR / "forecast_prophet.csv", index=False)

    return output_df, metrics


def plot_forecast(df, linear_forecast, prophet_forecast=None):
    """Save a chart containing previous sales and future model predictions."""
    plt.figure(figsize=(10, 5))
    plt.plot(df["Date"], df["Sales"], marker="o", label="Previous Sales")
    plt.plot(
        linear_forecast["Date"],
        linear_forecast["Predicted Sales"],
        marker="o",
        linestyle="--",
        label="Linear Regression",
    )

    if prophet_forecast is not None:
        plt.plot(
            prophet_forecast["Date"],
            prophet_forecast["Predicted Sales"],
            marker="o",
            linestyle="--",
            label="Prophet",
        )

    plt.title("Retail Sales Forecast")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "forecast_comparison.png")
    plt.close()


def main():
    """Run the forecasting workflow from the terminal."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    use_prophet = "--prophet" in sys.argv[1:]
    df = load_sales_data()
    plot_sales_history(df)

    linear_forecast, linear_metrics = train_linear_regression(df)
    metrics = [linear_metrics]
    prophet_forecast = None

    if use_prophet:
        try:
            prophet_forecast, prophet_metrics = train_prophet(df)
            metrics.append(prophet_metrics)
        except Exception as error:
            print(f"Prophet failed, only Linear Regression was saved: {error}")

    pd.DataFrame(metrics).to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    plot_forecast(df, linear_forecast, prophet_forecast)

    print("Training complete.")
    print(f"Outputs saved in: {OUTPUT_DIR}")
    print(linear_forecast)


if __name__ == "__main__":
    main()

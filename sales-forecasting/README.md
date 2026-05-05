# Retail Sales Forecasting Project

This project predicts future retail sales from historical monthly sales data.

It is designed as a beginner-friendly but portfolio-ready forecasting project. The app can compare Linear Regression and Prophet, validate uploaded CSV files, show model accuracy, generate business insights, and download forecast reports.

## Dataset Format

Every dataset in the `data` folder should use this simple format:

```text
Date,Sales
2021-01-01,820
2021-02-01,860
```

Required columns:

- `Date`: monthly date
- `Sales`: sales value for that month

Uploaded CSV files must use the same column names:

```text
Date,Sales
```

The included dataset is:

```text
data/retail_sales.csv
```

It contains 60 monthly records from January 2021 through December 2025.

## Project Structure

```text
sales-forecasting/
|-- data/
|   |-- retail_sales.csv
|-- models/
|-- outputs/
|-- app.py
|-- model.py
|-- requirements.txt
|-- README.md
```

## What The Project Shows

- Time series preprocessing
- Sales trend visualization
- Linear Regression forecasting
- Prophet forecasting
- Model comparison
- Accuracy metrics
- Actual vs predicted backtest chart
- Seasonality analysis
- Business insights
- Forecast CSV download
- Uploaded CSV validation
- Data quality report
- Full report download
- Streamlit dashboard deployment-ready structure

## Preprocessing Steps

The code:

1. Loads a CSV dataset from the `data` folder or from the upload widget.
2. Checks that `Date` and `Sales` columns exist.
3. Converts `Date` into datetime.
4. Converts `Sales` into numeric values.
5. Removes invalid rows.
6. Sorts rows by time.
7. Creates model features:
   - `year`
   - `month`
   - `time_index`

`time_index` is simply the month number in order. For example:

```text
2021-01 -> 0
2021-02 -> 1
2021-03 -> 2
```

It helps Linear Regression understand sales movement over time.

## Models

### Linear Regression

Linear Regression is used as the simple baseline model.

It uses:

```text
year
month
time_index
```

This model is easy to understand and useful as a first benchmark.

### Prophet

Prophet is used as the time-series model.

Prophet expects this format:

```text
ds,y
2021-01-01,820
2021-02-01,860
```

The code converts the project data like this:

```python
prophet_df = df[["Date", "Sales"]].rename(columns={"Date": "ds", "Sales": "y"})
```

Prophet output includes:

- `Predicted Sales`: best estimate
- `Lower Estimate`: lower possible estimate
- `Upper Estimate`: upper possible estimate

## Accuracy Metrics

The dashboard shows:

- `MAE`: Mean Absolute Error
- `RMSE`: Root Mean Squared Error
- `MAPE`: Mean Absolute Percentage Error

Lower values usually mean better model performance.

The app uses recent historical months as a backtest set, then compares:

```text
Actual Sales vs Model Predictions
```

This makes the project stronger because it does not only forecast the future; it also checks how well the models performed on known data.

## Streamlit Dashboard Features

The dashboard has these tabs:

### Overview

Shows the main forecast chart:

- Previous Sales
- Linear Regression forecast
- Prophet forecast
- Prophet estimate range when available

### Forecast

Shows the future forecast table and includes:

```text
Download Forecast CSV
Download Full Report
```

### Model Comparison

Shows:

- MAE
- RMSE
- MAPE
- Backtest chart
- Backtest table

### Dataset

Shows:

- Previous sales table
- Average sales by month
- Seasonality chart

### Data Quality

Shows:

- Rows in original dataset
- Rows after cleaning
- Missing Date values
- Missing Sales values
- Invalid Date values
- Invalid Sales values
- Duplicate dates
- Start and end date
- Highest and lowest sales

### Insights

Shows automatic business insights, such as:

- Latest month sales
- Month-over-month change
- Year-over-year change
- Highest sales month
- Lowest sales month
- Average predicted future sales

## Dataset Selector

The app automatically lists every `.csv` file in the `data` folder.

To add another dataset:

1. Put a new CSV file inside `data/`.
2. Make sure it has `Date` and `Sales` columns.
3. Restart Streamlit.
4. Select the dataset from the sidebar.

Example:

```text
data/store_sales.csv
data/monthly_sales.csv
data/retail_sales.csv
```

## Upload CSV With Validation

The sidebar also supports uploading a new CSV file.

The uploaded file must have:

```text
Date
Sales
```

The app validates the uploaded file before forecasting. It checks:

- Required columns exist
- Date values are valid
- Sales values are numeric
- At least 3 valid rows exist

If validation fails, the app shows a clear error message explaining what needs to be fixed.

## Full Report Export

The Forecast tab includes:

```text
Download Full Report
```

The report includes:

- Dataset name
- Data quality report
- Model accuracy metrics
- Forecast table
- Seasonality table
- Business insights

## Install Requirements

Run:

```bash
pip install -r requirements.txt
```

## Run The Streamlit App

Run:

```bash
streamlit run app.py
```

## Run The Training Script

Run Linear Regression only:

```bash
python model.py
```

Run Linear Regression and Prophet:

```bash
python model.py --prophet
```

Outputs are saved in:

```text
outputs/
```

Generated files include:

```text
forecast_linear_regression.csv
forecast_prophet.csv
forecast_comparison.png
metrics.csv
sales_history.png
```

## Resume Description

Retail Sales Forecasting Project

- Built a time-series forecasting dashboard using monthly retail sales data.
- Preprocessed historical Date/Sales data and created time-based model features.
- Trained and compared Linear Regression and Prophet forecasting models.
- Evaluated model performance using MAE, RMSE, and MAPE.
- Visualized previous sales, future predictions, seasonality, and backtest results.
- Added uploaded CSV validation, data quality checks, business insights, and downloadable reports in Streamlit.

## Common Mistakes To Avoid

- Do not ignore time order.
- Do not skip visualization.
- Do not use datasets without `Date` and `Sales`.
- Do not compare models without accuracy metrics.
- Do not claim one model is better without checking MAE/RMSE/MAPE.
- Do not treat forecasts as exact numbers; they are estimates.

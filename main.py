import subprocess
import sys
import os
import warnings
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

# Generate dataset if not present
if not os.path.exists("data/sales_data.csv"):
    subprocess.run([sys.executable, "data/generate_data.py"], check=True)

from src.preprocess import load_and_clean
from src.models import train_test_split_ts, run_linear_regression, run_polynomial_regression, run_arima, forecast_future
from src.evaluate import evaluate
from src.visualize import plot_predictions, plot_model_comparison, plot_residuals

# ── 1. Load & preprocess ──────────────────────────────────────────────────────
df = load_and_clean("data/sales_data.csv")

# ── 2. Train/test split (last 12 months = test) ───────────────────────────────
train, test = train_test_split_ts(df, test_months=12)
print(f"\nTrain: {len(train)} months | Test: {len(test)} months")

# ── 3. Train models ───────────────────────────────────────────────────────────
lr_preds, lr_model       = run_linear_regression(train, test)
poly_preds, poly_model   = run_polynomial_regression(train, test, degree=3)
arima_preds, arima_model = run_arima(train, test, order=(2, 1, 2))

# ── 4. Evaluate ───────────────────────────────────────────────────────────────
actual = test["sales"].values
results = [
    evaluate(actual, lr_preds,    "Linear Regression"),
    evaluate(actual, poly_preds,  "Polynomial Regression"),
    evaluate(actual, arima_preds, "ARIMA"),
]

# ── 5. Future forecast (next 12 months using best model) ─────────────────────
best = min(results, key=lambda x: x["RMSE"])
print(f"\nBest model by RMSE: {best['model']}")

future_df = forecast_future(
    df,
    model_type="arima" if "ARIMA" in best["model"] else "poly",
    steps=12,
    arima_fitted=arima_model,
    poly_model=poly_model
)
print("\nFuture Forecast (next 12 months):")
print(future_df[["date", "predicted_sales"]].to_string(index=False))

# ── 6. Visualize ──────────────────────────────────────────────────────────────
predictions_dict = {
    "Linear Regression": lr_preds,
    "Polynomial Regression": poly_preds,
    "ARIMA": arima_preds,
}
plot_predictions(train, test, predictions_dict, future_df=future_df)
plot_model_comparison(results)
plot_residuals(test, predictions_dict)

print("\nDone! All outputs saved to outputs/")

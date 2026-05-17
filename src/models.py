import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from statsmodels.tsa.arima.model import ARIMA


def train_test_split_ts(df, test_months=12):
    train = df.iloc[:-test_months]
    test = df.iloc[-test_months:]
    return train, test


def run_linear_regression(train, test):
    features = ["time_index", "month"]
    model = LinearRegression()
    model.fit(train[features], train["sales"])
    predictions = model.predict(test[features])
    return predictions, model


def run_polynomial_regression(train, test, degree=3):
    features = ["time_index", "month"]
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    model.fit(train[features], train["sales"])
    predictions = model.predict(test[features])
    return predictions, model


def run_arima(train, test, order=(2, 1, 2)):
    model = ARIMA(train["sales"].values, order=order)
    fitted = model.fit()
    predictions = fitted.forecast(steps=len(test))
    return predictions, fitted


def forecast_future(df, model_type, steps=12, arima_fitted=None, poly_model=None):
    last_idx = df["time_index"].max()
    last_date = df["date"].max()

    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=steps, freq="MS")
    future_df = pd.DataFrame({
        "date": future_dates,
        "time_index": np.arange(last_idx + 1, last_idx + 1 + steps),
        "month": future_dates.month
    })

    if model_type == "arima" and arima_fitted:
        future_df["predicted_sales"] = arima_fitted.forecast(steps=steps)
    elif model_type == "poly" and poly_model:
        future_df["predicted_sales"] = poly_model.predict(future_df[["time_index", "month"]])

    return future_df

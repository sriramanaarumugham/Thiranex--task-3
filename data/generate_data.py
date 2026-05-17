import pandas as pd
import numpy as np

np.random.seed(42)

months = pd.date_range(start="2018-01-01", periods=72, freq="MS")
trend = np.linspace(200, 500, 72)
seasonality = 50 * np.sin(2 * np.pi * np.arange(72) / 12)
noise = np.random.normal(0, 20, 72)

sales = trend + seasonality + noise

df = pd.DataFrame({"date": months, "sales": sales.round(2)})
df.to_csv("data/sales_data.csv", index=False)
print("Dataset saved to data/sales_data.csv")
print(df.head())

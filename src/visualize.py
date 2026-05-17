import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import os

os.makedirs("outputs", exist_ok=True)


def plot_predictions(train, test, predictions_dict, future_df=None, title="Sales Forecast"):
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(train["date"], train["sales"], label="Train Data", color="steelblue", linewidth=2)
    ax.plot(test["date"], test["sales"], label="Actual (Test)", color="green", linewidth=2)

    colors = ["red", "orange", "purple"]
    for i, (name, preds) in enumerate(predictions_dict.items()):
        ax.plot(test["date"], preds, label=f"{name} Prediction", linestyle="--", color=colors[i % len(colors)], linewidth=2)

    if future_df is not None:
        ax.plot(future_df["date"], future_df["predicted_sales"], label="Future Forecast", linestyle=":", color="darkred", linewidth=2, marker="o", markersize=4)
        ax.axvline(x=test["date"].iloc[-1], color="gray", linestyle="--", alpha=0.5, label="Forecast Start")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=45)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/forecast_plot.png", dpi=150)
    plt.show()
    print("Plot saved to outputs/forecast_plot.png")


def plot_model_comparison(results):
    models = [r["model"] for r in results]
    metrics = ["MAE", "RMSE", "MAPE"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, metric in zip(axes, metrics):
        values = [r[metric] for r in results]
        bars = ax.bar(models, values, color=["steelblue", "coral", "mediumseagreen"])
        ax.set_title(metric, fontweight="bold")
        ax.set_ylabel(metric)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f"{val:.2f}", ha="center", fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Model Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/model_comparison.png", dpi=150)
    plt.show()
    print("Comparison plot saved to outputs/model_comparison.png")


def plot_residuals(test, predictions_dict):
    fig, axes = plt.subplots(1, len(predictions_dict), figsize=(14, 4))
    if len(predictions_dict) == 1:
        axes = [axes]

    for ax, (name, preds) in zip(axes, predictions_dict.items()):
        residuals = test["sales"].values - preds
        ax.plot(test["date"], residuals, marker="o", markersize=4, linewidth=1.5, color="steelblue")
        ax.axhline(0, color="red", linestyle="--")
        ax.set_title(f"{name} Residuals", fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Residual")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("outputs/residuals_plot.png", dpi=150)
    plt.show()
    print("Residuals plot saved to outputs/residuals_plot.png")

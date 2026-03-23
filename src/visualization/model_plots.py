"""Model performance and feature importance plots."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

from src.visualization.style import apply_style, save_figure

logger = logging.getLogger(__name__)


def plot_feature_importance(
    shap_importance: pd.DataFrame, out_dir: Path, top_n: int = 20
) -> None:
    """Bar chart of top N features by mean absolute SHAP value."""
    apply_style()
    top = shap_importance.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(top)), top["mean_abs_shap"].values, color="#2196F3")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"].values)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Top {top_n} Feature Importance (SHAP)")

    save_figure(fig, out_dir / "feature_importance_shap.png")
    logger.info("Saved feature importance plot")


def plot_shap_beeswarm(
    shap_values: np.ndarray, X_sample: pd.DataFrame, out_dir: Path
) -> None:
    """SHAP beeswarm (summary) plot."""
    apply_style()
    fig, ax = plt.subplots(figsize=(12, 10))
    shap.summary_plot(shap_values, X_sample, show=False, max_display=20)
    save_figure(plt.gcf(), out_dir / "shap_beeswarm.png")
    logger.info("Saved SHAP beeswarm plot")


def plot_per_country_metrics(metrics_df: pd.DataFrame, out_dir: Path) -> None:
    """Bar chart of per-country RMSE and R-squared."""
    if metrics_df.empty:
        return

    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # RMSE
    metrics_sorted = metrics_df.sort_values("rmse")
    axes[0].barh(metrics_sorted["iso3"], metrics_sorted["rmse"], color="#F44336")
    axes[0].set_xlabel("RMSE")
    axes[0].set_title("Test RMSE by Country")

    # R-squared
    metrics_sorted = metrics_df.sort_values("r2", ascending=False)
    colors = ["#4CAF50" if r > 0 else "#F44336" for r in metrics_sorted["r2"]]
    axes[1].barh(metrics_sorted["iso3"], metrics_sorted["r2"], color=colors)
    axes[1].set_xlabel("R-squared")
    axes[1].set_title("Test R-squared by Country")
    axes[1].axvline(0, color="black", linewidth=0.5)

    plt.tight_layout()
    save_figure(fig, out_dir / "per_country_metrics.png")
    logger.info("Saved per-country metrics plot")


def plot_predicted_vs_actual(predictions: pd.DataFrame, out_dir: Path) -> None:
    """Scatter plot of predicted vs actual values."""
    if predictions.empty:
        return

    apply_style()
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(predictions["target"], predictions["predicted"],
               alpha=0.5, s=30, color="#2196F3")

    # 1:1 line
    lims = [0, max(predictions["target"].max(), predictions["predicted"].max()) * 1.1]
    ax.plot(lims, lims, "k--", alpha=0.5, label="Perfect prediction")

    ax.set_xlabel("Actual IPC Phase 3+ Share")
    ax.set_ylabel("Predicted IPC Phase 3+ Share")
    ax.set_title("Predicted vs Actual")
    ax.legend()
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    save_figure(fig, out_dir / "predicted_vs_actual.png")
    logger.info("Saved predicted vs actual plot")

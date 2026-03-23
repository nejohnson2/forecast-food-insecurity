"""Validation plots: residuals, calibration, annual comparison."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.visualization.style import apply_style, save_figure

logger = logging.getLogger(__name__)


def plot_residuals(residuals: pd.DataFrame, out_dir: Path) -> None:
    """Plot residual distributions and patterns."""
    if residuals.empty:
        return

    apply_style()

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. Residual histogram
    axes[0, 0].hist(residuals["residual"].dropna(), bins=50, color="#2196F3", alpha=0.7)
    axes[0, 0].axvline(0, color="red", linewidth=1)
    axes[0, 0].set_xlabel("Residual")
    axes[0, 0].set_title("Residual Distribution")

    # 2. Residual vs predicted
    axes[0, 1].scatter(residuals["predicted"], residuals["residual"],
                       alpha=0.3, s=15, color="#2196F3")
    axes[0, 1].axhline(0, color="red", linewidth=1)
    axes[0, 1].set_xlabel("Predicted")
    axes[0, 1].set_ylabel("Residual")
    axes[0, 1].set_title("Residual vs Predicted")

    # 3. Residual by country
    country_resid = residuals.groupby("iso3")["residual"].mean().sort_values()
    axes[1, 0].barh(country_resid.index, country_resid.values)
    axes[1, 0].axvline(0, color="red", linewidth=1)
    axes[1, 0].set_xlabel("Mean Residual")
    axes[1, 0].set_title("Mean Residual by Country")

    # 4. Q-Q plot
    from scipy import stats
    residual_clean = residuals["residual"].dropna().values
    if len(residual_clean) > 0:
        stats.probplot(residual_clean, plot=axes[1, 1])
        axes[1, 1].set_title("Q-Q Plot")

    plt.tight_layout()
    save_figure(fig, out_dir / "residual_diagnostics.png")
    logger.info("Saved residual diagnostic plots")


def plot_feature_ablation(ablation: pd.DataFrame, out_dir: Path) -> None:
    """Plot feature group ablation results."""
    if ablation.empty or len(ablation) < 2:
        return

    apply_style()

    # Exclude baseline row
    abl = ablation[ablation["group"] != "baseline"].sort_values("rmse_increase", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#F44336" if r > 0 else "#4CAF50" for r in abl["rmse_increase"]]
    ax.barh(abl["group"], abl["rmse_increase"], color=colors)
    ax.set_xlabel("RMSE Increase (when group removed)")
    ax.set_title("Feature Group Importance (Ablation Study)")
    ax.axvline(0, color="black", linewidth=0.5)

    save_figure(fig, out_dir / "feature_ablation.png")
    logger.info("Saved feature ablation plot")

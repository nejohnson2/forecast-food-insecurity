"""EDA visualization: distributions, correlations, missingness."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.visualization.style import apply_style, save_figure

logger = logging.getLogger(__name__)


def plot_missingness_map(panel: pd.DataFrame, out_dir: Path) -> None:
    """Heatmap of data availability by country and feature group."""
    apply_style()

    # Compute missingness rate per country per column
    exclude = {"iso3", "year_month", "split", "target"}
    feature_cols = [c for c in panel.columns if c not in exclude]

    missing_by_country = panel.groupby("iso3")[feature_cols].apply(
        lambda g: g.isnull().mean()
    )

    # Only show base features (not lags/rolling)
    base_cols = [c for c in feature_cols if "_lag" not in c and
                 "_rmean" not in c and "_rstd" not in c and
                 "_yoy_pct" not in c and "_anomaly" not in c]

    if not base_cols:
        base_cols = feature_cols[:30]

    fig, ax = plt.subplots(figsize=(max(12, len(base_cols) * 0.5), 8))
    sns.heatmap(
        missing_by_country[base_cols],
        cmap="YlOrRd_r", vmin=0, vmax=1,
        ax=ax, cbar_kws={"label": "Missing Rate"},
    )
    ax.set_title("Data Availability by Country (0=complete, 1=all missing)")
    plt.xticks(rotation=45, ha="right", fontsize=8)

    save_figure(fig, out_dir / "missingness_map.png")
    logger.info("Saved missingness map")


def plot_target_distribution(panel: pd.DataFrame, out_dir: Path) -> None:
    """Distribution of the IPC Phase 3+ target variable."""
    apply_style()

    target = panel["target"].dropna() if "target" in panel.columns else panel.get("ipc_phase3plus_share", pd.Series()).dropna()

    if target.empty:
        logger.warning("No target data for distribution plot")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Histogram
    axes[0].hist(target * 100, bins=40, color="#2196F3", alpha=0.7, edgecolor="white")
    axes[0].set_xlabel("IPC Phase 3+ Share (%)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Target Variable Distribution")

    # By country
    if "iso3" in panel.columns:
        country_means = panel.groupby("iso3")["target"].mean().dropna().sort_values(ascending=False)
        axes[1].barh(country_means.index, country_means.values * 100, color="#FF9800")
        axes[1].set_xlabel("Mean Phase 3+ Share (%)")
        axes[1].set_title("Mean Target by Country")

    plt.tight_layout()
    save_figure(fig, out_dir / "target_distribution.png")
    logger.info("Saved target distribution plot")

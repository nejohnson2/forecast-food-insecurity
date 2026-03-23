"""Forecast visualization: time series with uncertainty bands."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.visualization.style import apply_style, save_figure

logger = logging.getLogger(__name__)


def plot_country_forecasts(
    residuals: pd.DataFrame,
    forecasts: pd.DataFrame | None,
    out_dir: Path,
    countries: list[str] | None = None,
) -> None:
    """Plot time series of actual vs predicted for each country."""
    if residuals.empty:
        return

    apply_style()

    if countries is None:
        countries = sorted(residuals["iso3"].unique())

    # Create subplot grid
    n_countries = len(countries)
    n_cols = 4
    n_rows = (n_countries + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = axes.flatten() if n_countries > 1 else [axes]

    for i, iso3 in enumerate(countries):
        if i >= len(axes):
            break

        ax = axes[i]
        country_data = residuals[residuals["iso3"] == iso3].sort_values("year_month")

        if country_data.empty:
            ax.set_title(iso3)
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes)
            continue

        # Plot actual and predicted
        x = range(len(country_data))
        ax.plot(x, country_data["target"].values, "o-", markersize=3,
                label="Actual", color="#2196F3")
        ax.plot(x, country_data["predicted"].values, "o-", markersize=3,
                label="Predicted", color="#F44336", alpha=0.7)

        # Color background by split
        for split, color in [("train", "#E3F2FD"), ("val", "#FFF3E0"), ("test", "#FFEBEE")]:
            mask = country_data["split"] == split
            if mask.any():
                indices = [j for j, m in enumerate(mask.values) if m]
                if indices:
                    ax.axvspan(min(indices) - 0.5, max(indices) + 0.5,
                              alpha=0.2, color=color)

        ax.set_title(iso3, fontsize=11, fontweight="bold")
        ax.set_ylabel("Phase 3+ Share")

        # Sparse x-axis labels
        n_ticks = min(6, len(country_data))
        tick_idx = [int(j) for j in range(0, len(country_data), max(1, len(country_data) // n_ticks))]
        ax.set_xticks(tick_idx)
        ax.set_xticklabels(
            [country_data.iloc[j]["year_month"] for j in tick_idx],
            rotation=45, fontsize=7,
        )

        if i == 0:
            ax.legend(fontsize=8)

    # Hide empty axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("IPC Phase 3+ Predictions by Country", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, out_dir / "country_forecasts.png")
    logger.info("Saved country forecast plots")

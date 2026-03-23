"""Scenario analysis visualization: counterfactual waterfalls and risk profiles."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.visualization.style import apply_style, save_figure

logger = logging.getLogger(__name__)


def plot_counterfactual_waterfall(
    counterfactuals: pd.DataFrame, out_dir: Path, top_countries: int = 10
) -> None:
    """Waterfall chart showing scenario impacts per country."""
    if counterfactuals.empty:
        return

    apply_style()

    scenarios = counterfactuals["scenario_name"].unique()

    for scenario in scenarios:
        scenario_data = counterfactuals[counterfactuals["scenario_name"] == scenario]
        scenario_data = scenario_data.sort_values("delta", ascending=False)

        if len(scenario_data) > top_countries:
            scenario_data = scenario_data.head(top_countries)

        fig, ax = plt.subplots(figsize=(10, 6))

        colors = ["#F44336" if d > 0 else "#4CAF50" for d in scenario_data["delta"]]
        ax.barh(scenario_data["iso3"], scenario_data["delta"] * 100, color=colors)
        ax.set_xlabel("Change in Phase 3+ Share (percentage points)")
        ax.set_title(f"Scenario: {scenario_data.iloc[0]['scenario_description']}")
        ax.axvline(0, color="black", linewidth=0.5)

        save_figure(fig, out_dir / f"counterfactual_{scenario}.png")

    logger.info("Saved counterfactual waterfall plots for %d scenarios", len(scenarios))


def plot_risk_profiles(risk_profiles: pd.DataFrame, out_dir: Path) -> None:
    """Plot risk profile distributions and rankings."""
    if risk_profiles.empty:
        return

    apply_style()

    # 1. Vulnerability ranking
    fig, ax = plt.subplots(figsize=(10, 8))
    sorted_profiles = risk_profiles.sort_values("vulnerability_score", ascending=True)

    bars = ax.barh(
        sorted_profiles["iso3"],
        sorted_profiles["vulnerability_score"],
        color=plt.cm.YlOrRd(
            sorted_profiles["vulnerability_score"] /
            sorted_profiles["vulnerability_score"].max()
        ),
    )
    ax.set_xlabel("Vulnerability Score")
    ax.set_title("Country Vulnerability Rankings (SRP)")
    save_figure(fig, out_dir / "vulnerability_ranking.png")

    # 2. Prediction distribution box plot
    fig, ax = plt.subplots(figsize=(12, 6))

    # Create box plot data from percentiles
    box_data = []
    for _, row in sorted_profiles.iterrows():
        box_data.append({
            "iso3": row["iso3"],
            "median": row["median_pred"] * 100,
            "p25": row["p25"] * 100,
            "p75": row["p75"] * 100,
            "p5": row["p5"] * 100,
            "p95": row["p95"] * 100,
            "baseline": row["baseline_pred"] * 100,
        })

    box_df = pd.DataFrame(box_data).sort_values("median", ascending=False)

    y_pos = range(len(box_df))
    ax.barh(y_pos, box_df["p95"] - box_df["p5"], left=box_df["p5"],
            color="#FFCDD2", alpha=0.5, label="5th-95th percentile")
    ax.barh(y_pos, box_df["p75"] - box_df["p25"], left=box_df["p25"],
            color="#EF9A9A", alpha=0.7, label="25th-75th percentile")
    ax.scatter(box_df["median"], y_pos, color="#D32F2F", zorder=5,
              s=40, label="Median")
    ax.scatter(box_df["baseline"], y_pos, color="#1976D2", zorder=5,
              s=40, marker="D", label="Baseline")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(box_df["iso3"])
    ax.set_xlabel("Predicted Phase 3+ Share (%)")
    ax.set_title("SRP Risk Profile Distributions")
    ax.legend(loc="lower right")

    save_figure(fig, out_dir / "risk_profile_distributions.png")

    # 3. Exceedance probability heatmap
    exceed_cols = [c for c in risk_profiles.columns if c.startswith("p_exceed_")]
    if exceed_cols:
        fig, ax = plt.subplots(figsize=(10, 8))

        heatmap_data = risk_profiles.set_index("iso3")[exceed_cols]
        renamed_cols = [c.replace("p_exceed_", "").replace("pct", "%") for c in exceed_cols]
        heatmap_data.columns = renamed_cols
        heatmap_data = heatmap_data.sort_values(renamed_cols[-1], ascending=False)

        sns.heatmap(
            heatmap_data, annot=True, fmt=".0%", cmap="YlOrRd",
            ax=ax, vmin=0, vmax=1,
        )
        ax.set_title("Probability of Exceeding Phase 3+ Thresholds")
        ax.set_xlabel("Threshold")

        save_figure(fig, out_dir / "exceedance_heatmap.png")

    logger.info("Saved risk profile plots")

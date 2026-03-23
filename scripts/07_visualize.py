"""Script 07: Generate all publication-ready figures.

Reads saved results (no re-computation) and generates plots.

Usage:
    python scripts/07_visualize.py          # Full run
    python scripts/07_visualize.py --dev     # Dev run
"""

import logging
import sys

sys.path.insert(0, ".")

import numpy as np
import pandas as pd

from src.config import load_config
from src.utils import load_parquet, parse_dev_flag, setup_logging
from src.visualization.eda_plots import plot_missingness_map, plot_target_distribution
from src.visualization.forecast_plots import plot_country_forecasts
from src.visualization.model_plots import (
    plot_feature_importance,
    plot_per_country_metrics,
    plot_predicted_vs_actual,
    plot_shap_beeswarm,
)
from src.visualization.scenario_plots import plot_counterfactual_waterfall, plot_risk_profiles
from src.visualization.validation_plots import plot_feature_ablation, plot_residuals

logger = logging.getLogger(__name__)


def main():
    dev = parse_dev_flag()
    setup_logging("07_visualize")
    config = load_config(dev=dev)

    logger.info("=" * 60)
    logger.info("VISUALIZATION — %s mode", "DEV" if dev else "FULL")
    logger.info("=" * 60)

    fig_dir = config.get_path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    suffix = "_dev" if dev else ""
    val_dir = config.get_path("validation")
    scen_dir = config.get_path("scenarios")
    pred_dir = config.get_path("predictions")
    panel_dir = config.get_path("panels")

    # --- EDA ---
    logger.info("--- EDA Plots ---")
    panel = load_parquet(panel_dir / f"panel{suffix}.parquet")
    if panel is not None:
        plot_missingness_map(panel, fig_dir)
        plot_target_distribution(panel, fig_dir)

    # --- Model Performance ---
    logger.info("--- Model Plots ---")

    shap_importance = load_parquet(val_dir / "shap_importance.parquet")
    if shap_importance is not None:
        plot_feature_importance(shap_importance, fig_dir)

    shap_values = load_parquet(val_dir / "shap_values.parquet")
    if shap_values is not None and panel is not None:
        # Reconstruct X_sample from index
        plot_shap_beeswarm(shap_values.values, shap_values, fig_dir)

    country_metrics = load_parquet(val_dir / "per_country_metrics.parquet")
    if country_metrics is not None:
        plot_per_country_metrics(country_metrics, fig_dir)

    test_preds = load_parquet(pred_dir / "test_predictions.parquet")
    if test_preds is not None:
        plot_predicted_vs_actual(test_preds, fig_dir)

    # --- Forecast ---
    logger.info("--- Forecast Plots ---")
    residuals = load_parquet(val_dir / "residuals.parquet")
    if residuals is not None:
        plot_country_forecasts(residuals, None, fig_dir, config.country_list)

    # --- Scenarios ---
    logger.info("--- Scenario Plots ---")
    counterfactuals = load_parquet(scen_dir / "shap_counterfactuals.parquet")
    if counterfactuals is not None:
        plot_counterfactual_waterfall(counterfactuals, fig_dir)

    risk_profiles = load_parquet(scen_dir / "risk_profiles.parquet")
    if risk_profiles is not None:
        plot_risk_profiles(risk_profiles, fig_dir)

    # --- Validation ---
    logger.info("--- Validation Plots ---")
    if residuals is not None:
        plot_residuals(residuals, fig_dir)

    ablation = load_parquet(val_dir / "feature_ablation.parquet")
    if ablation is not None:
        plot_feature_ablation(ablation, fig_dir)

    logger.info("All figures saved to %s", fig_dir)


if __name__ == "__main__":
    main()

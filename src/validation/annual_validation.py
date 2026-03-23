"""Validate model predictions against annual FAO PoU and World Bank poverty."""

import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import Config
from src.modeling.train import get_feature_columns
from src.utils import save_parquet

logger = logging.getLogger(__name__)


def validate_against_annual(
    panel: pd.DataFrame,
    model,
    config: Config,
) -> pd.DataFrame:
    """Validate model predictions against annual benchmarks.

    1. Generate predictions for all country-months with features
    2. Aggregate monthly predictions to annual averages
    3. Compare with annual FAO PoU and World Bank poverty headcount
    4. Compute Spearman rank correlation per year

    Returns:
        DataFrame with annual validation metrics.
    """
    feature_cols = get_feature_columns(panel)

    # Generate predictions for all rows with sufficient features
    has_features = panel[feature_cols].notna().sum(axis=1) > len(feature_cols) * 0.3
    pred_panel = panel[has_features].copy()
    pred_panel["predicted"] = model.predict(pred_panel[feature_cols])
    pred_panel["predicted"] = pred_panel["predicted"].clip(0, 1)

    # Extract year
    pred_panel["year"] = pred_panel["year_month"].str[:4].astype(int)

    # Aggregate to annual averages
    annual = (
        pred_panel.groupby(["iso3", "year"])
        .agg(
            mean_predicted=("predicted", "mean"),
            mean_target=("target", "mean"),
            n_months=("predicted", "count"),
        )
        .reset_index()
    )

    results = []

    # Validate against PoU
    if "pou_pct_monthly" in panel.columns:
        pou = (
            panel[panel["pou_pct"].notna()]
            .groupby(["iso3"])
            .apply(lambda g: g.assign(year=g["year_month"].str[:4].astype(int)))
            .reset_index(drop=True)
        )
        pou_annual = pou.groupby(["iso3", "year"])["pou_pct"].first().reset_index()

        merged = annual.merge(pou_annual, on=["iso3", "year"], how="inner")

        if len(merged) > 5:
            # Overall correlation
            rho, p_val = spearmanr(merged["mean_predicted"], merged["pou_pct"])
            results.append({
                "metric": "pou_spearman_overall",
                "value": float(rho),
                "p_value": float(p_val),
                "n_obs": len(merged),
            })
            logger.info("PoU Spearman correlation: %.3f (p=%.4f, n=%d)",
                       rho, p_val, len(merged))

            # Per-year rank correlation
            for year, ygroup in merged.groupby("year"):
                if len(ygroup) >= 5:
                    rho_y, p_y = spearmanr(ygroup["mean_predicted"], ygroup["pou_pct"])
                    results.append({
                        "metric": f"pou_spearman_{year}",
                        "value": float(rho_y),
                        "p_value": float(p_y),
                        "n_obs": len(ygroup),
                    })

    # Validate against poverty headcount
    if "poverty_headcount" in panel.columns:
        pov = panel[panel["poverty_headcount"].notna()].copy()
        pov["year"] = pov["year_month"].str[:4].astype(int)
        pov_annual = pov.groupby(["iso3", "year"])["poverty_headcount"].first().reset_index()

        merged_pov = annual.merge(pov_annual, on=["iso3", "year"], how="inner")

        if len(merged_pov) > 5:
            rho, p_val = spearmanr(merged_pov["mean_predicted"], merged_pov["poverty_headcount"])
            results.append({
                "metric": "poverty_spearman_overall",
                "value": float(rho),
                "p_value": float(p_val),
                "n_obs": len(merged_pov),
            })
            logger.info("Poverty Spearman correlation: %.3f (p=%.4f, n=%d)",
                       rho, p_val, len(merged_pov))

    # Directional accuracy: does the model correctly rank countries?
    if "target" in annual.columns:
        target_annual = annual.dropna(subset=["mean_target"])
        for year, ygroup in target_annual.groupby("year"):
            if len(ygroup) >= 5:
                rho_t, p_t = spearmanr(ygroup["mean_predicted"], ygroup["mean_target"])
                results.append({
                    "metric": f"target_rank_corr_{year}",
                    "value": float(rho_t),
                    "p_value": float(p_t),
                    "n_obs": len(ygroup),
                })

    results_df = pd.DataFrame(results)

    # Save
    out_dir = config.get_path("validation")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_parquet(results_df, out_dir / "annual_validation.parquet")
    results_df.to_csv(out_dir / "annual_validation.csv", index=False)

    # Save annual predictions for visualization
    save_parquet(annual, out_dir / "annual_predictions.parquet")

    logger.info("Annual validation: %d metrics computed", len(results_df))
    return results_df

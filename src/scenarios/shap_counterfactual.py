"""SHAP-based counterfactual scenario analysis.

Perturb individual features or feature groups and measure the change in
predicted food insecurity.
"""

import logging

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from src.config import Config
from src.modeling.train import get_feature_columns
from src.utils import save_parquet

logger = logging.getLogger(__name__)


def run_counterfactual_analysis(
    panel: pd.DataFrame,
    model: xgb.XGBRegressor,
    config: Config,
    explainer: shap.TreeExplainer | None = None,
) -> pd.DataFrame:
    """Run SHAP-based counterfactual perturbation analysis.

    For each country's latest state, perturbs feature groups and computes
    the effect on predicted food insecurity.

    Returns:
        DataFrame with scenario results.
    """
    feature_cols = get_feature_columns(panel)
    feature_groups = config.features_cfg.get("feature_groups", {})

    if explainer is None:
        explainer = shap.TreeExplainer(model)

    # Define scenarios to test
    scenarios = _define_scenarios(feature_groups)

    all_results = []

    for iso3 in config.country_list:
        country_data = panel[panel["iso3"] == iso3].sort_values("year_month")
        if country_data.empty:
            continue

        latest = country_data.iloc[-1]
        X_baseline = country_data.iloc[[-1]][feature_cols]

        # Baseline prediction
        baseline_pred = float(model.predict(X_baseline)[0])
        baseline_shap = explainer.shap_values(X_baseline)[0]

        for scenario in scenarios:
            X_perturbed = X_baseline.copy()

            # Apply perturbation
            for feat, perturbation in scenario["perturbations"].items():
                matching_cols = _match_feature_columns(feat, feature_cols)
                for col in matching_cols:
                    if col in X_perturbed.columns:
                        X_perturbed[col] = _apply_perturbation(
                            X_perturbed[col].values[0], perturbation
                        )

            # Perturbed prediction
            perturbed_pred = float(model.predict(X_perturbed)[0])
            perturbed_shap = explainer.shap_values(X_perturbed)[0]

            # Compute SHAP contribution change per feature group
            group_effects = {}
            for group_name, group_feats in feature_groups.items():
                group_indices = [
                    i for i, c in enumerate(feature_cols)
                    if any(gf in c for gf in group_feats)
                ]
                if group_indices:
                    baseline_contrib = float(np.sum(baseline_shap[group_indices]))
                    perturbed_contrib = float(np.sum(perturbed_shap[group_indices]))
                    group_effects[f"shap_delta_{group_name}"] = perturbed_contrib - baseline_contrib

            all_results.append({
                "iso3": iso3,
                "year_month": latest["year_month"],
                "scenario_name": scenario["name"],
                "scenario_description": scenario["description"],
                "baseline_pred": baseline_pred,
                "perturbed_pred": max(0, min(1, perturbed_pred)),
                "delta": perturbed_pred - baseline_pred,
                **group_effects,
            })

    results = pd.DataFrame(all_results)

    # Save
    out_dir = config.get_path("scenarios")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_parquet(results, out_dir / "shap_counterfactuals.parquet")
    results.to_csv(out_dir / "shap_counterfactuals.csv", index=False)

    logger.info("SHAP counterfactual analysis: %d scenario-country pairs", len(results))
    return results


def _define_scenarios(feature_groups: dict) -> list[dict]:
    """Define counterfactual scenarios to test."""
    return [
        {
            "name": "oil_price_spike_30pct",
            "description": "Oil price increases by 30%",
            "perturbations": {"crude_oil_price": ("multiply", 1.3)},
        },
        {
            "name": "oil_price_spike_50pct",
            "description": "Oil price increases by 50%",
            "perturbations": {"crude_oil_price": ("multiply", 1.5)},
        },
        {
            "name": "food_price_spike_30pct",
            "description": "Food prices increase by 30%",
            "perturbations": {
                "food_price_index": ("multiply", 1.3),
                "food_price_index_global": ("multiply", 1.3),
                "grains_price_index": ("multiply", 1.3),
            },
        },
        {
            "name": "drought",
            "description": "Severe drought: precipitation drops 50%, soil moisture drops 40%",
            "perturbations": {
                "precipitation": ("multiply", 0.5),
                "soil_moisture": ("multiply", 0.6),
                "ndvi_mean": ("multiply", 0.7),
            },
        },
        {
            "name": "conflict_surge",
            "description": "Conflict events double",
            "perturbations": {
                "conflict_events": ("multiply", 2.0),
                "conflict_fatalities": ("multiply", 2.0),
                "battles": ("multiply", 2.0),
                "violence_against_civilians": ("multiply", 2.0),
            },
        },
        {
            "name": "peace",
            "description": "Conflict drops to zero",
            "perturbations": {
                "conflict_events": ("set", 0),
                "conflict_fatalities": ("set", 0),
                "battles": ("set", 0),
                "violence_against_civilians": ("set", 0),
            },
        },
        {
            "name": "combined_crisis",
            "description": "Oil +30%, drought, conflict doubles",
            "perturbations": {
                "crude_oil_price": ("multiply", 1.3),
                "precipitation": ("multiply", 0.5),
                "soil_moisture": ("multiply", 0.6),
                "conflict_events": ("multiply", 2.0),
            },
        },
        {
            "name": "favorable",
            "description": "Good rains, stable prices, low conflict",
            "perturbations": {
                "precipitation": ("multiply", 1.2),
                "soil_moisture": ("multiply", 1.2),
                "ndvi_mean": ("multiply", 1.1),
                "food_price_index": ("multiply", 0.9),
                "conflict_events": ("multiply", 0.5),
            },
        },
    ]


def _match_feature_columns(pattern: str, feature_cols: list[str]) -> list[str]:
    """Find feature columns matching a base name (including lags, rolling, etc.)."""
    return [c for c in feature_cols if c == pattern or c.startswith(f"{pattern}_")]


def _apply_perturbation(value: float, perturbation: tuple) -> float:
    """Apply a perturbation to a feature value."""
    method, amount = perturbation
    if method == "multiply":
        return value * amount if not np.isnan(value) else value
    elif method == "set":
        return amount
    elif method == "add":
        return value + amount if not np.isnan(value) else value
    return value

"""SRP-style stochastic risk profiling via correlated shock simulation.

Inspired by IFPRI's Systematic Risk Profiling framework:
1. Estimate the historical joint distribution of feature groups
2. Sample 1000+ correlated shock scenarios via Gaussian copula
3. Run each scenario through the model
4. Produce probabilistic risk profiles per country
"""

import logging

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from tqdm import tqdm

from src.config import Config
from src.constants import SEEDS
from src.modeling.train import get_feature_columns
from src.utils import save_parquet

logger = logging.getLogger(__name__)


def run_srp_simulation(
    panel: pd.DataFrame,
    model: xgb.XGBRegressor,
    config: Config,
) -> pd.DataFrame:
    """Run SRP-style correlated shock simulation.

    Returns:
        DataFrame with n_scenarios x n_countries rows, each with a predicted outcome.
    """
    np.random.seed(SEEDS["scenario_sampling"])

    feature_cols = get_feature_columns(panel)
    feature_groups = config.features_cfg.get("feature_groups", {})
    n_scenarios = config.n_scenarios

    # Step 1: Estimate joint distribution from training data
    logger.info("Step 1: Estimating joint distribution of shocks")
    train_mask = panel["split"].isin(["train", "val"]) & panel["target"].notna()
    train_data = panel.loc[train_mask, feature_cols].copy()

    # Identify shock-relevant base features (not lags/rolling — those are derived)
    shock_features = _identify_shock_features(feature_cols, feature_groups)
    logger.info("Identified %d shock features for copula fitting", len(shock_features))

    # Fit copula to shock features
    copula_model = _fit_gaussian_copula(train_data, shock_features)
    if copula_model is None:
        logger.error("Copula fitting failed — aborting SRP simulation")
        return pd.DataFrame()

    # Step 2: Sample shock scenarios
    logger.info("Step 2: Sampling %d correlated shock scenarios", n_scenarios)
    shock_samples = _sample_scenarios(copula_model, n_scenarios, shock_features)

    # Step 3: For each country, apply shocks and predict
    logger.info("Step 3: Running scenarios through model")
    all_results = []

    for iso3 in tqdm(config.country_list, desc="SRP simulation"):
        country_data = panel[panel["iso3"] == iso3].sort_values("year_month")
        if country_data.empty:
            continue

        latest = country_data.iloc[-1]
        X_baseline = country_data.iloc[[-1]][feature_cols].values

        # Baseline prediction
        baseline_pred = float(model.predict(
            country_data.iloc[[-1]][feature_cols]
        )[0])

        # Apply each shock scenario
        for scenario_idx in range(n_scenarios):
            X_shocked = _apply_shock_scenario(
                X_baseline.copy(),
                feature_cols,
                shock_features,
                shock_samples[scenario_idx],
            )

            X_shocked_df = pd.DataFrame(X_shocked, columns=feature_cols)
            pred = float(model.predict(X_shocked_df)[0])
            pred = max(0.0, min(1.0, pred))

            all_results.append({
                "iso3": iso3,
                "scenario_id": scenario_idx,
                "year_month": latest["year_month"],
                "baseline_pred": baseline_pred,
                "scenario_pred": pred,
                "delta": pred - baseline_pred,
            })

    results = pd.DataFrame(all_results)

    # Save
    out_dir = config.get_path("scenarios")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_parquet(results, out_dir / "srp_scenarios.parquet")

    logger.info("SRP simulation complete: %d scenario-country pairs", len(results))
    return results


def _identify_shock_features(
    feature_cols: list[str], feature_groups: dict
) -> list[str]:
    """Identify base features to use for shock simulation.

    Uses only base features (not lags/rolling) from relevant groups.
    """
    shock_groups = ["prices", "climate", "conflict", "agro_climate", "macro"]
    base_features = set()
    for group in shock_groups:
        feats = feature_groups.get(group, [])
        for feat in feats:
            if feat in feature_cols:
                base_features.add(feat)

    return sorted(base_features)


def _fit_gaussian_copula(
    data: pd.DataFrame, features: list[str]
) -> dict | None:
    """Fit a Gaussian copula to the training data.

    Steps:
    1. Transform each marginal to uniform via empirical CDF (rank transform)
    2. Transform uniform to standard normal via inverse normal CDF
    3. Estimate the correlation matrix of the normal-transformed data

    Returns:
        Dict with 'correlation_matrix', 'marginals' (empirical distributions)
    """
    available = [f for f in features if f in data.columns]
    if len(available) < 2:
        logger.warning("Not enough features for copula fitting")
        return None

    # Drop rows with too many NaNs
    sub = data[available].dropna(thresh=len(available) // 2)
    if len(sub) < 30:
        logger.warning("Not enough observations for copula (%d)", len(sub))
        return None

    # Fill remaining NaNs with column median
    sub = sub.fillna(sub.median())

    # Step 1: Rank transform to uniform [0, 1]
    n = len(sub)
    ranks = sub.rank() / (n + 1)  # Avoid 0 and 1

    # Step 2: Transform to standard normal
    normal_data = pd.DataFrame(
        stats.norm.ppf(ranks.values),
        columns=available,
        index=sub.index,
    )

    # Handle inf values from ppf
    normal_data = normal_data.replace([np.inf, -np.inf], np.nan)
    normal_data = normal_data.fillna(0)

    # Step 3: Estimate correlation matrix
    corr_matrix = normal_data.corr().values

    # Ensure positive semi-definite
    eigvals = np.linalg.eigvalsh(corr_matrix)
    if eigvals.min() < 0:
        # Nearest PSD matrix
        corr_matrix = _nearest_psd(corr_matrix)

    # Store marginal distributions (mean, std, min, max) for back-transform
    marginals = {}
    for feat in available:
        col = sub[feat]
        marginals[feat] = {
            "mean": float(col.mean()),
            "std": float(col.std()),
            "min": float(col.min()),
            "max": float(col.max()),
            "q25": float(col.quantile(0.25)),
            "q75": float(col.quantile(0.75)),
            "values": col.values,  # For empirical quantile back-transform
        }

    logger.info("Copula fitted: %d features, %d observations, "
                "min eigenvalue: %.4f",
                len(available), len(sub), np.linalg.eigvalsh(corr_matrix).min())

    return {
        "features": available,
        "correlation_matrix": corr_matrix,
        "marginals": marginals,
    }


def _sample_scenarios(
    copula_model: dict, n_scenarios: int, shock_features: list[str]
) -> np.ndarray:
    """Sample correlated shock scenarios from the fitted copula.

    Returns:
        Array of shape (n_scenarios, n_features) with values in original scale.
    """
    features = copula_model["features"]
    corr = copula_model["correlation_matrix"]
    marginals = copula_model["marginals"]
    n_features = len(features)

    # Sample from multivariate normal
    mean = np.zeros(n_features)
    samples_normal = np.random.multivariate_normal(mean, corr, size=n_scenarios)

    # Transform normal → uniform → original scale
    samples_original = np.zeros_like(samples_normal)
    for j, feat in enumerate(features):
        # Normal → uniform
        u = stats.norm.cdf(samples_normal[:, j])

        # Uniform → original scale via empirical quantile
        empirical = marginals[feat]["values"]
        samples_original[:, j] = np.quantile(empirical, u)

    return samples_original


def _apply_shock_scenario(
    X: np.ndarray,
    feature_cols: list[str],
    shock_features: list[str],
    shock_values: np.ndarray,
) -> np.ndarray:
    """Apply a shock scenario to a feature vector.

    Replaces the base feature values and propagates to derived features
    (lags, rolling) by scaling proportionally.
    """
    X = X.copy()
    col_idx = {c: i for i, c in enumerate(feature_cols)}

    for j, feat in enumerate(shock_features):
        if feat not in col_idx:
            continue

        idx = col_idx[feat]
        original_val = X[0, idx]

        if original_val != 0 and not np.isnan(original_val):
            # Compute scaling factor
            scale = shock_values[j] / original_val

            # Apply to base feature
            X[0, idx] = shock_values[j]

            # Propagate to derived features (lags, rolling mean/std)
            for derived_col in feature_cols:
                if derived_col.startswith(f"{feat}_") and derived_col != feat:
                    derived_idx = col_idx[derived_col]
                    if not np.isnan(X[0, derived_idx]):
                        X[0, derived_idx] *= scale
        else:
            X[0, idx] = shock_values[j]

    return X


def _nearest_psd(matrix: np.ndarray) -> np.ndarray:
    """Find the nearest positive semi-definite matrix."""
    eigvals, eigvecs = np.linalg.eigh(matrix)
    eigvals = np.maximum(eigvals, 1e-8)
    result = eigvecs @ np.diag(eigvals) @ eigvecs.T
    # Ensure diagonal is 1 (correlation matrix)
    d = np.sqrt(np.diag(result))
    result = result / np.outer(d, d)
    return result

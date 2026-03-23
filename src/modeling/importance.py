"""Feature importance analysis: SHAP values and gain-based importance."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from src.config import Config
from src.modeling.train import get_feature_columns
from src.utils import save_parquet

logger = logging.getLogger(__name__)


def compute_importance(
    panel: pd.DataFrame,
    model: xgb.XGBRegressor,
    config: Config,
    max_samples: int = 1000,
) -> dict:
    """Compute feature importance using SHAP and XGBoost gain.

    Returns:
        Dict with 'shap_values', 'shap_importance', 'gain_importance' DataFrames,
        and 'explainer' for downstream use.
    """
    feature_cols = get_feature_columns(panel)

    # Use train+val data for SHAP background
    data_mask = panel["split"].isin(["train", "val"]) & panel["target"].notna()
    X = panel.loc[data_mask, feature_cols]

    # Subsample for speed
    if len(X) > max_samples:
        X_sample = X.sample(max_samples, random_state=42)
    else:
        X_sample = X

    # 1. SHAP values
    logger.info("Computing SHAP values for %d samples...", len(X_sample))
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Mean absolute SHAP importance
    shap_importance = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)

    # 2. Gain-based importance from XGBoost
    gain_importance = pd.DataFrame({
        "feature": feature_cols,
        "gain": [model.feature_importances_[i] for i in range(len(feature_cols))],
    }).sort_values("gain", ascending=False)

    # Save results
    out_dir = config.get_path("validation")
    out_dir.mkdir(parents=True, exist_ok=True)

    save_parquet(shap_importance, out_dir / "shap_importance.parquet")
    shap_importance.to_csv(out_dir / "shap_importance.csv", index=False)

    save_parquet(gain_importance, out_dir / "gain_importance.parquet")
    gain_importance.to_csv(out_dir / "gain_importance.csv", index=False)

    # Save SHAP values matrix for visualization
    shap_df = pd.DataFrame(shap_values, columns=feature_cols, index=X_sample.index)
    save_parquet(shap_df, out_dir / "shap_values.parquet")

    # Log top features
    logger.info("Top 15 features by SHAP importance:")
    for _, row in shap_importance.head(15).iterrows():
        logger.info("  %-45s %.4f", row["feature"], row["mean_abs_shap"])

    return {
        "explainer": explainer,
        "shap_values": shap_values,
        "shap_importance": shap_importance,
        "gain_importance": gain_importance,
        "X_sample": X_sample,
    }

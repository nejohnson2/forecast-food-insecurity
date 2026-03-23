"""Model diagnostics: residual analysis, calibration, feature ablation."""

import logging

import numpy as np
import pandas as pd

from src.config import Config
from src.modeling.train import compute_metrics, get_feature_columns
from src.utils import save_parquet

logger = logging.getLogger(__name__)


def run_diagnostics(panel: pd.DataFrame, model, config: Config) -> dict:
    """Run comprehensive model diagnostics.

    Returns:
        Dict of diagnostic DataFrames.
    """
    feature_cols = get_feature_columns(panel)
    out_dir = config.get_path("validation")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # 1. Residual analysis
    results["residuals"] = _residual_analysis(panel, model, feature_cols, out_dir)

    # 2. Country-level bias check
    results["bias"] = _bias_check(panel, model, feature_cols, out_dir)

    # 3. Feature group ablation
    results["ablation"] = _feature_ablation(panel, model, feature_cols, config, out_dir)

    return results


def _residual_analysis(
    panel: pd.DataFrame, model, feature_cols: list[str], out_dir
) -> pd.DataFrame:
    """Compute residuals and check for patterns."""
    mask = panel["target"].notna()
    data = panel[mask].copy()

    if data.empty:
        return pd.DataFrame()

    data["predicted"] = model.predict(data[feature_cols])
    data["residual"] = data["target"] - data["predicted"]
    data["abs_residual"] = data["residual"].abs()

    # Summary stats
    logger.info("Residual statistics:")
    logger.info("  Mean:   %.4f", data["residual"].mean())
    logger.info("  Std:    %.4f", data["residual"].std())
    logger.info("  Median: %.4f", data["residual"].median())
    logger.info("  MAE:    %.4f", data["abs_residual"].mean())

    # Save residuals for plotting
    save_cols = ["iso3", "year_month", "split", "target", "predicted", "residual"]
    save_parquet(data[save_cols], out_dir / "residuals.parquet")

    return data[save_cols]


def _bias_check(
    panel: pd.DataFrame, model, feature_cols: list[str], out_dir
) -> pd.DataFrame:
    """Check for systematic bias by country."""
    mask = panel["target"].notna()
    data = panel[mask].copy()

    if data.empty:
        return pd.DataFrame()

    data["predicted"] = model.predict(data[feature_cols])
    data["residual"] = data["target"] - data["predicted"]

    bias = (
        data.groupby("iso3")
        .agg(
            mean_residual=("residual", "mean"),
            std_residual=("residual", "std"),
            n_obs=("residual", "count"),
        )
        .reset_index()
        .sort_values("mean_residual")
    )

    # Flag significantly biased countries (|mean residual| > 2 * SE)
    bias["se"] = bias["std_residual"] / np.sqrt(bias["n_obs"])
    bias["significant_bias"] = bias["mean_residual"].abs() > 2 * bias["se"]

    biased = bias[bias["significant_bias"]]
    if not biased.empty:
        logger.warning("Countries with significant prediction bias:")
        for _, row in biased.iterrows():
            direction = "under-predicts" if row["mean_residual"] > 0 else "over-predicts"
            logger.warning("  %s: mean residual=%.4f (%s)", row["iso3"], row["mean_residual"], direction)

    save_parquet(bias, out_dir / "country_bias.parquet")
    return bias


def _feature_ablation(
    panel: pd.DataFrame, model, feature_cols: list[str],
    config: Config, out_dir,
) -> pd.DataFrame:
    """Measure performance degradation when dropping each feature group."""
    import xgboost as xgb

    feature_groups = config.features_cfg.get("feature_groups", {})

    test_mask = (panel["split"] == "test") & panel["target"].notna()
    if test_mask.sum() < 10:
        logger.warning("Not enough test data for ablation study")
        return pd.DataFrame()

    X_test = panel.loc[test_mask, feature_cols]
    y_test = panel.loc[test_mask, "target"]

    # Baseline metrics
    y_pred_base = model.predict(X_test)
    base_metrics = compute_metrics(y_test.values, y_pred_base)
    logger.info("Ablation baseline — RMSE: %.4f, R²: %.4f",
                base_metrics["rmse"], base_metrics["r2"])

    results = [{"group": "baseline", **base_metrics}]

    # Ablate each feature group by setting to NaN (XGBoost handles natively)
    for group_name, group_feats in feature_groups.items():
        ablation_cols = [
            c for c in feature_cols
            if any(gf in c for gf in group_feats)
        ]

        if not ablation_cols:
            continue

        X_ablated = X_test.copy()
        X_ablated[ablation_cols] = np.nan

        y_pred_abl = model.predict(X_ablated)
        abl_metrics = compute_metrics(y_test.values, y_pred_abl)

        rmse_increase = abl_metrics["rmse"] - base_metrics["rmse"]
        r2_decrease = base_metrics["r2"] - abl_metrics["r2"]

        results.append({
            "group": group_name,
            "n_features_ablated": len(ablation_cols),
            "rmse_increase": rmse_increase,
            "r2_decrease": r2_decrease,
            **abl_metrics,
        })

        logger.info("  Drop %-15s (%2d features): RMSE +%.4f, R² -%.4f",
                    group_name, len(ablation_cols), rmse_increase, r2_decrease)

    ablation_df = pd.DataFrame(results)
    ablation_df = ablation_df.sort_values("rmse_increase", ascending=False)

    save_parquet(ablation_df, out_dir / "feature_ablation.parquet")
    ablation_df.to_csv(out_dir / "feature_ablation.csv", index=False)

    return ablation_df

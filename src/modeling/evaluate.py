"""Model evaluation: compute and save metrics."""

import logging
from pathlib import Path

import pandas as pd

from src.config import Config
from src.modeling.train import compute_per_country_metrics, get_feature_columns
from src.utils import save_parquet

logger = logging.getLogger(__name__)


def evaluate_and_save(panel, model, config: Config) -> dict:
    """Run full evaluation and save results."""
    feature_cols = get_feature_columns(panel)

    # Per-country metrics on test set
    country_metrics = compute_per_country_metrics(panel, model, feature_cols)

    if not country_metrics.empty:
        out_dir = config.get_path("validation")
        out_dir.mkdir(parents=True, exist_ok=True)

        save_parquet(country_metrics, out_dir / "per_country_metrics.parquet")
        country_metrics.to_csv(out_dir / "per_country_metrics.csv", index=False)

        logger.info("Per-country test metrics:")
        for _, row in country_metrics.iterrows():
            logger.info("  %s: RMSE=%.4f, MAE=%.4f, R²=%.4f (n=%d)",
                       row["iso3"], row["rmse"], row["mae"], row["r2"], row["n_obs"])

    # Generate predictions for full test set
    test_mask = (panel["split"] == "test") & panel["target"].notna()
    if test_mask.sum() > 0:
        test_data = panel[test_mask].copy()
        test_data["predicted"] = model.predict(test_data[feature_cols])

        pred_dir = config.get_path("predictions")
        pred_dir.mkdir(parents=True, exist_ok=True)

        save_cols = ["iso3", "year_month", "target", "predicted"]
        save_parquet(test_data[save_cols], pred_dir / "test_predictions.parquet")

    return country_metrics.to_dict(orient="records") if not country_metrics.empty else {}

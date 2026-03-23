"""Final panel assembly and temporal train/test split."""

import logging
from pathlib import Path

import pandas as pd

from src.config import Config
from src.processing.clean import clean_dataset, report_missingness
from src.processing.features import engineer_features
from src.processing.interpolate import interpolate_annual_to_monthly
from src.processing.merge import merge_panel
from src.utils import save_parquet

logger = logging.getLogger(__name__)


def build_panel(config: Config) -> pd.DataFrame:
    """Build the complete analysis panel: merge, clean, engineer features, split.

    Returns:
        Complete panel with features, target, and train/val/test split labels.
    """
    # Step 1: Merge all data sources
    logger.info("Step 1/5: Merging data sources")
    panel = merge_panel(config)

    # Step 2: Clean
    logger.info("Step 2/5: Cleaning data")
    # Coerce all non-identifier columns to numeric (fixes object types from merges)
    for col in panel.columns:
        if col not in ["iso3", "year_month"]:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    numeric_cols = [
        c for c in panel.columns
        if c not in ["iso3", "year_month"] and pd.api.types.is_numeric_dtype(panel[c])
    ]
    panel = clean_dataset(panel, numeric_cols=numeric_cols)

    # Step 3: Interpolate annual validation targets
    logger.info("Step 3/5: Interpolating validation targets")
    panel = interpolate_annual_to_monthly(panel)

    # Step 4: Feature engineering
    logger.info("Step 4/5: Engineering features")
    panel = engineer_features(panel, config)

    # Step 5: Temporal train/val/test split
    logger.info("Step 5/5: Applying temporal split")
    panel = apply_temporal_split(panel, config)

    # Drop features with >70% missingness
    panel = drop_high_missingness(panel, threshold=0.7)

    # Final report
    report_missingness(panel, label="final panel")
    _log_panel_summary(panel)

    return panel


def apply_temporal_split(panel: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Add a 'split' column based on temporal boundaries.

    - train: everything before validation start
    - val: 12 months before test
    - test: most recent 12 months with target data
    """
    panel = panel.sort_values(["iso3", "year_month"]).copy()

    # Determine split boundaries based on available target data
    has_target = panel["target"].notna()
    if has_target.sum() == 0:
        logger.warning("No target observations — all data marked as 'train'")
        panel["split"] = "train"
        return panel

    target_dates = panel.loc[has_target, "year_month"].sort_values()
    max_date = target_dates.max()

    # Test: last 12 months of target data
    test_start = pd.Period(max_date, freq="M") - 11
    test_start_str = str(test_start).replace("/", "-")[:7]

    # Validation: 12 months before test
    val_start = test_start - 12
    val_start_str = str(val_start).replace("/", "-")[:7]

    panel["split"] = "train"
    panel.loc[panel["year_month"] >= val_start_str, "split"] = "val"
    panel.loc[panel["year_month"] >= test_start_str, "split"] = "test"

    for split_name in ["train", "val", "test"]:
        mask = (panel["split"] == split_name) & panel["target"].notna()
        logger.info("Split '%s': %d rows with target", split_name, mask.sum())

    return panel


def drop_high_missingness(
    panel: pd.DataFrame, threshold: float = 0.7
) -> pd.DataFrame:
    """Drop feature columns with missingness above threshold."""
    exclude = {"iso3", "year_month", "target", "split",
               "pou_pct", "poverty_headcount", "pou_pct_monthly",
               "poverty_headcount_monthly", "pop_analyzed"}
    feature_cols = [c for c in panel.columns if c not in exclude]

    missing_rates = panel[feature_cols].isnull().mean()
    high_missing = missing_rates[missing_rates > threshold].index.tolist()

    if high_missing:
        logger.info("Dropping %d columns with >%.0f%% missingness: %s",
                    len(high_missing), threshold * 100, high_missing[:10])
        panel = panel.drop(columns=high_missing)

    return panel


def save_panel(panel: pd.DataFrame, config: Config) -> Path:
    """Save the panel to the configured panels directory."""
    panels_dir = config.get_path("panels")
    suffix = "_dev" if config.dev else ""
    path = panels_dir / f"panel{suffix}.parquet"
    save_parquet(panel, path)
    return path


def _log_panel_summary(panel: pd.DataFrame) -> None:
    """Log summary statistics of the final panel."""
    logger.info("=" * 50)
    logger.info("PANEL SUMMARY")
    logger.info("  Shape: %d rows x %d columns", *panel.shape)
    logger.info("  Countries: %d", panel["iso3"].nunique())
    logger.info("  Date range: %s to %s",
                panel["year_month"].min(), panel["year_month"].max())
    if "target" in panel.columns:
        logger.info("  Target observations: %d (%.1f%%)",
                    panel["target"].notna().sum(),
                    panel["target"].notna().mean() * 100)
    if "split" in panel.columns:
        logger.info("  Split distribution: %s",
                    panel["split"].value_counts().to_dict())
    logger.info("=" * 50)

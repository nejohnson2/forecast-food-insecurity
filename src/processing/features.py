"""Feature engineering: lags, rolling statistics, anomalies, seasonal encoding."""

import logging

import numpy as np
import pandas as pd

from src.config import Config
from src.utils import compute_anomaly

logger = logging.getLogger(__name__)


def engineer_features(panel: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Apply all feature engineering to the merged panel.

    Args:
        panel: Merged country-month panel with raw features
        config: Configuration object

    Returns:
        Panel with engineered features added
    """
    lag_cfg = config.features_cfg.get("lag_config", {})
    lags = lag_cfg.get("default_lags", [1, 3, 6, 12])
    windows = lag_cfg.get("rolling_windows", [3, 6, 12])

    panel = panel.sort_values(["iso3", "year_month"]).reset_index(drop=True)

    # Identify numeric feature columns (exclude target, identifiers, validation-only)
    exclude_cols = {
        "iso3", "year_month", "pop_analyzed",
        "pou_pct", "poverty_headcount",  # Validation targets, not features
    }
    target_cols = [c for c in panel.columns if c.startswith("ipc_")]
    exclude_cols.update(target_cols)

    feature_cols = [
        c for c in panel.columns
        if c not in exclude_cols and pd.api.types.is_numeric_dtype(panel[c])
    ]

    logger.info("Engineering features for %d base columns", len(feature_cols))

    # 1. Lagged features
    panel = _add_lags(panel, feature_cols, lags)

    # 2. Rolling statistics
    panel = _add_rolling_stats(panel, feature_cols, windows)

    # 3. Year-over-year change
    panel = _add_yoy_change(panel, feature_cols)

    # 4. Climate anomalies (z-score relative to same calendar month)
    climate_cols = [c for c in feature_cols if any(
        term in c for term in ["temp", "precip", "soil_moisture", "ndvi", "solar"]
    )]
    panel = _add_seasonal_anomalies(panel, climate_cols)

    # 5. Calendar features (cyclical encoding)
    panel = _add_calendar_features(panel)

    # 6. Country encoding (categorical for XGBoost)
    panel["country_code"] = panel["iso3"].astype("category").cat.codes

    # 7. Align features to forecast horizon (shift target)
    horizon = config.model_cfg.get("forecast", {}).get("horizon_months", 6)
    panel = align_features_to_target(panel, horizon)

    n_features = len([c for c in panel.columns if c not in exclude_cols])
    logger.info("Feature engineering complete: %d total features", n_features)

    return panel


def _add_lags(
    df: pd.DataFrame, cols: list[str], lags: list[int]
) -> pd.DataFrame:
    """Add lagged features for specified columns within each country."""
    for col in cols:
        for lag in lags:
            lag_name = f"{col}_lag{lag}"
            df[lag_name] = df.groupby("iso3")[col].shift(lag)
    logger.info("Added %d lag features", len(cols) * len(lags))
    return df


def _add_rolling_stats(
    df: pd.DataFrame, cols: list[str], windows: list[int]
) -> pd.DataFrame:
    """Add rolling mean and std for specified columns."""
    count = 0
    for col in cols:
        for window in windows:
            grouped = df.groupby("iso3")[col]
            df[f"{col}_rmean{window}"] = grouped.transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
            df[f"{col}_rstd{window}"] = grouped.transform(
                lambda x: x.rolling(window, min_periods=2).std()
            )
            count += 2
    logger.info("Added %d rolling features", count)
    return df


def _add_yoy_change(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Add year-over-year percent change (12-month difference)."""
    for col in cols:
        prev = df.groupby("iso3")[col].shift(12)
        df[f"{col}_yoy_pct"] = ((df[col] - prev) / prev.abs().clip(lower=1e-10)) * 100
    logger.info("Added %d YoY change features", len(cols))
    return df


def _add_seasonal_anomalies(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Add z-score anomaly relative to the same calendar month."""
    if not cols:
        return df

    df["_month"] = df["year_month"].str[5:7].astype(int)

    for col in cols:
        df[f"{col}_anomaly"] = compute_anomaly(df[col], df["_month"])

    df = df.drop(columns=["_month"])
    logger.info("Added %d seasonal anomaly features", len(cols))
    return df


def _add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical month encoding (sin/cos)."""
    month = df["year_month"].str[5:7].astype(int)
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    logger.info("Added calendar features (month_sin, month_cos)")
    return df


def align_features_to_target(df: pd.DataFrame, horizon: int = 6) -> pd.DataFrame:
    """Align features at time t with target at time t + horizon.

    Shifts the target variable backward so that each row contains:
    - Features: values observed at time t
    - Target: IPC phase3+ share at time t + horizon

    This ensures no look-ahead bias in the forecast.
    """
    target_col = "ipc_phase3plus_share"
    if target_col not in df.columns:
        logger.warning("Target column '%s' not found — skipping alignment", target_col)
        return df

    df = df.sort_values(["iso3", "year_month"]).copy()
    df["target"] = df.groupby("iso3")[target_col].shift(-horizon)

    n_valid = df["target"].notna().sum()
    logger.info("Target alignment (horizon=%d): %d valid target observations", horizon, n_valid)

    return df

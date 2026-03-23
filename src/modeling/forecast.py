"""Generate 6-month-ahead forecasts for all countries."""

import logging
from datetime import datetime

import pandas as pd
import xgboost as xgb

from src.config import Config
from src.modeling.train import get_feature_columns
from src.utils import save_parquet

logger = logging.getLogger(__name__)


def generate_forecasts(
    panel: pd.DataFrame,
    model: xgb.XGBRegressor,
    config: Config,
) -> pd.DataFrame:
    """Generate 6-month-ahead forecasts using the latest available features.

    For each country, takes the most recent feature row and predicts
    the IPC Phase 3+ share at t + forecast_horizon.
    """
    feature_cols = get_feature_columns(panel)
    horizon = config.model_cfg.get("forecast", {}).get("horizon_months", 6)

    forecasts = []
    for iso3 in config.country_list:
        country_data = panel[panel["iso3"] == iso3].sort_values("year_month")
        if country_data.empty:
            continue

        # Use the most recent row with sufficient features
        # Use iloc[[-1]] instead of iloc[-1].to_frame().T to preserve dtypes
        features = country_data.iloc[[-1]][feature_cols]

        # Check feature completeness
        n_missing = features.isnull().sum().sum()
        n_total = len(feature_cols)

        pred = float(model.predict(features)[0])
        # Clip to valid range
        pred = max(0.0, min(1.0, pred))

        # Compute forecast target date
        latest_ym = country_data.iloc[-1]["year_month"]
        latest_period = pd.Period(latest_ym, freq="M")
        target_period = latest_period + horizon
        target_ym = str(target_period)[:7]

        forecasts.append({
            "iso3": iso3,
            "forecast_date": latest_ym,
            "target_date": target_ym,
            "predicted_phase3plus_share": pred,
            "feature_completeness": (n_total - n_missing) / n_total,
        })

    result = pd.DataFrame(forecasts)

    # Save
    pred_dir = config.get_path("predictions")
    pred_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_parquet(result, pred_dir / f"forecast_{timestamp}.parquet")
    result.to_csv(pred_dir / f"forecast_{timestamp}.csv", index=False)

    logger.info("Forecasts generated for %d countries", len(result))
    for _, row in result.iterrows():
        logger.info("  %s: %.1f%% Phase 3+ by %s (features %.0f%% complete)",
                    row["iso3"],
                    row["predicted_phase3plus_share"] * 100,
                    row["target_date"],
                    row["feature_completeness"] * 100)

    return result

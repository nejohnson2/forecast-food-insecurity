"""Expanding-window temporal cross-validation."""

import logging

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import Config

logger = logging.getLogger(__name__)


def expanding_window_cv(
    panel: pd.DataFrame,
    feature_cols: list[str],
    config: Config,
) -> dict:
    """Run expanding-window temporal cross-validation.

    Starting from a minimum training window, expands the training set
    forward by step_months and evaluates on the next n_forecast_months.

    Returns:
        Dict with keys: fold_rmse, fold_mae, fold_r2, fold_details
    """
    cv_cfg = config.model_cfg.get("temporal_cv", {})
    min_train_months = cv_cfg.get("min_train_months", 36)
    step_months = cv_cfg.get("step_months", 3)
    n_forecast = cv_cfg.get("n_forecast_months", 6)

    # Only use training split data
    train_panel = panel[panel["split"] == "train"].copy()
    if train_panel.empty:
        # If no explicit train split, use all data before test
        train_panel = panel[panel["split"] != "test"].copy()

    train_panel = train_panel.sort_values("year_month")
    all_months = sorted(train_panel["year_month"].unique())

    if len(all_months) < min_train_months + n_forecast:
        logger.warning("Not enough months for CV (%d available, need %d)",
                       len(all_months), min_train_months + n_forecast)
        return {"fold_rmse": [], "fold_mae": [], "fold_r2": [], "fold_details": []}

    xgb_params = config.xgb_params.copy()
    early_stopping = xgb_params.pop("early_stopping_rounds", 50)
    n_estimators = xgb_params.pop("n_estimators", 1000)
    seed = xgb_params.pop("seed", 42)

    fold_rmse, fold_mae, fold_r2 = [], [], []
    fold_details = []

    # Generate fold cutoff indices
    cutoff_indices = list(range(min_train_months, len(all_months) - n_forecast, step_months))

    logger.info("Temporal CV: %d folds, %d min train months, %d step, %d forecast",
                len(cutoff_indices), min_train_months, step_months, n_forecast)

    for fold_idx, cutoff in enumerate(cutoff_indices):
        train_months = all_months[:cutoff]
        val_months = all_months[cutoff:cutoff + n_forecast]

        train_mask = (
            train_panel["year_month"].isin(train_months) &
            train_panel["target"].notna()
        )
        val_mask = (
            train_panel["year_month"].isin(val_months) &
            train_panel["target"].notna()
        )

        X_tr = train_panel.loc[train_mask, feature_cols]
        y_tr = train_panel.loc[train_mask, "target"]
        X_va = train_panel.loc[val_mask, feature_cols]
        y_va = train_panel.loc[val_mask, "target"]

        if len(X_tr) < 10 or len(X_va) < 2:
            continue

        model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            random_state=seed,
            **xgb_params,
        )

        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            verbose=0,
        )

        y_pred = model.predict(X_va)

        rmse = float(np.sqrt(np.mean((y_va - y_pred) ** 2)))
        mae = float(np.mean(np.abs(y_va - y_pred)))
        r2 = float(1 - np.sum((y_va - y_pred) ** 2) / np.sum((y_va - y_va.mean()) ** 2)) \
            if y_va.std() > 0 else 0.0

        fold_rmse.append(rmse)
        fold_mae.append(mae)
        fold_r2.append(r2)

        fold_details.append({
            "fold": fold_idx,
            "train_end": train_months[-1],
            "val_start": val_months[0],
            "val_end": val_months[-1],
            "n_train": len(X_tr),
            "n_val": len(X_va),
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
        })

        logger.info("  Fold %d: train→%s, val %s–%s, RMSE=%.4f, R²=%.4f",
                    fold_idx, train_months[-1], val_months[0], val_months[-1],
                    rmse, r2)

    return {
        "fold_rmse": fold_rmse,
        "fold_mae": fold_mae,
        "fold_r2": fold_r2,
        "fold_details": fold_details,
    }

"""XGBoost model training with temporal cross-validation."""

import logging
from datetime import datetime

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import Config
from src.modeling.registry import log_experiment, save_model
from src.validation.temporal_cv import expanding_window_cv

logger = logging.getLogger(__name__)


def get_feature_columns(panel: pd.DataFrame) -> list[str]:
    """Identify feature columns (exclude target, identifiers, metadata)."""
    exclude = {
        "iso3", "year_month", "target", "split",
        "pop_analyzed", "pou_pct", "poverty_headcount",
        "pou_pct_monthly", "poverty_headcount_monthly",
        "ipc_phase1_share", "ipc_phase2_share", "ipc_phase3plus_share",
    }
    return [c for c in panel.columns if c not in exclude and
            pd.api.types.is_numeric_dtype(panel[c])]


def coerce_numeric(panel: pd.DataFrame) -> pd.DataFrame:
    """Coerce all feature columns to numeric dtype (fixes object cols from parquet)."""
    exclude = {"iso3", "year_month", "split"}
    for col in panel.columns:
        if col not in exclude and panel[col].dtype == object:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    return panel


def train_model(panel: pd.DataFrame, config: Config) -> tuple[xgb.XGBRegressor, dict]:
    """Train XGBoost model on the panel data.

    1. Run temporal cross-validation
    2. Train final model on all train+val data
    3. Evaluate on test set
    4. Save model and log experiment

    Returns:
        Tuple of (trained model, metrics dict)
    """
    feature_cols = get_feature_columns(panel)
    logger.info("Training with %d features", len(feature_cols))

    # Step 1: Temporal cross-validation
    logger.info("Running temporal cross-validation...")
    cv_results = expanding_window_cv(panel, feature_cols, config)

    cv_metrics = {
        "cv_rmse_mean": np.mean(cv_results["fold_rmse"]),
        "cv_rmse_std": np.std(cv_results["fold_rmse"]),
        "cv_mae_mean": np.mean(cv_results["fold_mae"]),
        "cv_r2_mean": np.mean(cv_results["fold_r2"]),
    }
    logger.info("CV RMSE: %.4f ± %.4f", cv_metrics["cv_rmse_mean"], cv_metrics["cv_rmse_std"])
    logger.info("CV MAE:  %.4f ± %.4f", cv_metrics["cv_mae_mean"], np.std(cv_results["fold_mae"]))
    logger.info("CV R²:   %.4f ± %.4f", cv_metrics["cv_r2_mean"], np.std(cv_results["fold_r2"]))

    # Step 2: Train final model on train + val data
    train_val_mask = panel["split"].isin(["train", "val"]) & panel["target"].notna()
    test_mask = (panel["split"] == "test") & panel["target"].notna()

    X_train = panel.loc[train_val_mask, feature_cols]
    y_train = panel.loc[train_val_mask, "target"]

    xgb_params = config.xgb_params
    early_stopping = xgb_params.pop("early_stopping_rounds", 50)
    n_estimators = xgb_params.pop("n_estimators", 1000)
    seed = xgb_params.pop("seed", 42)

    model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        random_state=seed,
        **xgb_params,
    )

    # If we have test data, use it for early stopping
    if test_mask.sum() > 0:
        X_test = panel.loc[test_mask, feature_cols]
        y_test = panel.loc[test_mask, "target"]

        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=50,
        )

        # Test metrics
        y_pred = model.predict(X_test)
        test_metrics = compute_metrics(y_test, y_pred)
        logger.info("Test RMSE: %.4f, MAE: %.4f, R²: %.4f",
                    test_metrics["rmse"], test_metrics["mae"], test_metrics["r2"])
    else:
        model.fit(X_train, y_train, verbose=50)
        test_metrics = {}

    # Combine all metrics
    all_metrics = {**cv_metrics, **{f"test_{k}": v for k, v in test_metrics.items()}}
    all_metrics["n_train"] = int(train_val_mask.sum())
    all_metrics["n_test"] = int(test_mask.sum())
    all_metrics["n_features"] = len(feature_cols)

    # Step 3: Save model
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_model(model, config, all_metrics, feature_cols, run_id)
    log_experiment(config, run_id, all_metrics)

    return model, all_metrics


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute regression metrics."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": float(np.corrcoef(y_true, y_pred)[0, 1])
        if len(y_true) > 1 else 0.0,
    }


def compute_per_country_metrics(
    panel: pd.DataFrame, model: xgb.XGBRegressor, feature_cols: list[str]
) -> pd.DataFrame:
    """Compute metrics broken down by country."""
    test_mask = (panel["split"] == "test") & panel["target"].notna()
    test_data = panel[test_mask].copy()

    if test_data.empty:
        return pd.DataFrame()

    test_data["predicted"] = model.predict(test_data[feature_cols])

    results = []
    for iso3, group in test_data.groupby("iso3"):
        if len(group) < 2:
            continue
        metrics = compute_metrics(group["target"].values, group["predicted"].values)
        metrics["iso3"] = iso3
        metrics["n_obs"] = len(group)
        results.append(metrics)

    return pd.DataFrame(results).sort_values("rmse")

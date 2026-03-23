"""Model registry: save/load XGBoost models with metadata."""

import json
import logging
from datetime import datetime
from pathlib import Path

import xgboost as xgb

from src.config import Config

logger = logging.getLogger(__name__)


def save_model(
    model: xgb.XGBRegressor,
    config: Config,
    metrics: dict,
    feature_names: list[str],
    run_id: str | None = None,
) -> Path:
    """Save a trained model with its metadata.

    Returns:
        Path to the saved model directory.
    """
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    model_dir = config.get_path("models") / run_id
    model_dir.mkdir(parents=True, exist_ok=True)

    # Save XGBoost model
    model_path = model_dir / "model.json"
    model.save_model(str(model_path))

    # Save metadata
    metadata = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "config_hash": config.config_hash,
        "dev_mode": config.dev,
        "countries": config.country_list,
        "date_range": {"start": config.date_start, "end": config.date_end},
        "xgb_params": config.xgb_params,
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "metrics": metrics,
    }

    meta_path = model_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    logger.info("Model saved to %s", model_dir)
    return model_dir


def load_model(model_dir: Path) -> tuple[xgb.XGBRegressor, dict]:
    """Load a model and its metadata from a directory.

    Returns:
        Tuple of (model, metadata dict)
    """
    model_path = model_dir / "model.json"
    meta_path = model_dir / "metadata.json"

    model = xgb.XGBRegressor()
    model.load_model(str(model_path))

    with open(meta_path) as f:
        metadata = json.load(f)

    logger.info("Loaded model from %s (run_id=%s)", model_dir, metadata.get("run_id"))
    return model, metadata


def load_latest(config: Config) -> tuple[xgb.XGBRegressor, dict] | None:
    """Load the most recently saved model."""
    models_dir = config.get_path("models")
    if not models_dir.exists():
        logger.warning("No models directory found")
        return None

    model_dirs = sorted(
        [d for d in models_dir.iterdir() if d.is_dir()],
        key=lambda d: d.name,
        reverse=True,
    )

    if not model_dirs:
        logger.warning("No saved models found")
        return None

    return load_model(model_dirs[0])


def log_experiment(config: Config, run_id: str, metrics: dict, notes: str = "") -> None:
    """Append a row to the experiments CSV log."""
    import csv

    log_path = config.get_path("logs").parent / "experiments.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = log_path.exists()

    row = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "config_hash": config.config_hash,
        "dev_mode": config.dev,
        "n_countries": len(config.country_list),
        **{f"metric_{k}": v for k, v in metrics.items()},
        "notes": notes,
    }

    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    logger.info("Experiment logged to %s", log_path)

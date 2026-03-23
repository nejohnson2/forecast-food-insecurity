"""Shared utility functions."""

import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)


def setup_logging(script_name: str, log_dir: Path | None = None) -> None:
    """Configure logging to both file and console."""
    if log_dir is None:
        log_dir = PROJECT_ROOT / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{script_name}_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logger.info("Logging to %s", log_file)


def parse_dev_flag() -> bool:
    """Check for --dev flag in command line arguments."""
    return "--dev" in sys.argv


def ensure_dirs(*paths: Path) -> None:
    """Create directories if they don't exist."""
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def midpoint_month(start_date: str, end_date: str) -> str:
    """Compute the midpoint month between two dates.

    Args:
        start_date: ISO date string (YYYY-MM-DD or YYYY-MM)
        end_date: ISO date string

    Returns:
        Year-month string (YYYY-MM)
    """
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    midpoint = start + (end - start) / 2
    return midpoint.strftime("%Y-%m")


def make_country_month_skeleton(
    iso3_list: list[str], start: str, end: str
) -> pd.DataFrame:
    """Create a Cartesian product of countries × months.

    Returns DataFrame with columns: iso3, year_month
    """
    months = pd.period_range(start, end, freq="M").strftime("%Y-%m").tolist()
    rows = [(iso3, ym) for iso3 in iso3_list for ym in months]
    return pd.DataFrame(rows, columns=["iso3", "year_month"])


def compute_anomaly(
    series: pd.Series, month_col: pd.Series, min_years: int = 3
) -> pd.Series:
    """Compute z-score anomaly relative to the same calendar month.

    Args:
        series: Values to compute anomaly for
        month_col: Corresponding month integers (1-12)
        min_years: Minimum observations needed per month

    Returns:
        Z-score anomaly series
    """
    df = pd.DataFrame({"value": series, "month": month_col})
    stats = df.groupby("month")["value"].agg(["mean", "std"])

    anomaly = pd.Series(np.nan, index=series.index)
    for month, row in stats.iterrows():
        mask = month_col == month
        if row["std"] > 0 and mask.sum() >= min_years:
            anomaly[mask] = (series[mask] - row["mean"]) / row["std"]
    return anomaly


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    """Save DataFrame as parquet with directory creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info("Saved %s (%d rows, %d cols)", path.name, len(df), len(df.columns))


def load_parquet(path: Path, coerce_numeric: bool = False) -> pd.DataFrame | None:
    """Load parquet file, returning None if it doesn't exist."""
    if path.exists():
        df = pd.read_parquet(path)
        if coerce_numeric:
            exclude = {"iso3", "year_month", "split"}
            for col in df.columns:
                if col not in exclude and df[col].dtype == object:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
        logger.info("Loaded %s (%d rows)", path.name, len(df))
        return df
    logger.warning("File not found: %s", path)
    return None

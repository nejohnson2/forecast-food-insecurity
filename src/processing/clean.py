"""Data cleaning: standardize formats, handle outliers, ensure consistency."""

import logging

import numpy as np
import pandas as pd
import pycountry

logger = logging.getLogger(__name__)


def standardize_iso3(df: pd.DataFrame, col: str = "iso3") -> pd.DataFrame:
    """Validate and standardize ISO3 country codes."""
    valid_codes = {c.alpha_3 for c in pycountry.countries}
    invalid = df[~df[col].isin(valid_codes)][col].unique()
    if len(invalid) > 0:
        logger.warning("Invalid ISO3 codes found and dropped: %s", invalid)
        df = df[df[col].isin(valid_codes)].copy()
    return df


def standardize_year_month(df: pd.DataFrame, col: str = "year_month") -> pd.DataFrame:
    """Ensure year_month is in YYYY-MM format."""
    if col not in df.columns:
        return df

    df = df.copy()
    # Handle various date formats
    df[col] = df[col].astype(str).str[:7]

    # Validate format
    valid_mask = df[col].str.match(r"^\d{4}-\d{2}$")
    if not valid_mask.all():
        n_invalid = (~valid_mask).sum()
        logger.warning("Dropping %d rows with invalid year_month format", n_invalid)
        df = df[valid_mask].copy()

    return df


def clip_outliers(
    df: pd.DataFrame,
    columns: list[str],
    n_sigma: float = 3.0,
    group_col: str = "iso3",
) -> pd.DataFrame:
    """Clip outliers beyond n_sigma standard deviations within each group."""
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            continue

        if group_col and group_col in df.columns:
            stats = df.groupby(group_col)[col].agg(["mean", "std"])
            for group, row in stats.iterrows():
                mask = df[group_col] == group
                lower = row["mean"] - n_sigma * row["std"]
                upper = row["mean"] + n_sigma * row["std"]
                if row["std"] > 0:
                    df.loc[mask, col] = df.loc[mask, col].clip(lower, upper)
        else:
            mean = df[col].mean()
            std = df[col].std()
            if std > 0:
                df[col] = df[col].clip(mean - n_sigma * std, mean + n_sigma * std)

    return df


def report_missingness(df: pd.DataFrame, label: str = "") -> pd.DataFrame:
    """Log missingness rates per column and return summary."""
    missing = df.isnull().mean().sort_values(ascending=False)
    missing = missing[missing > 0]

    if len(missing) > 0:
        logger.info("Missingness report %s:", f"({label})" if label else "")
        for col, rate in missing.items():
            logger.info("  %-35s %.1f%%", col, rate * 100)
    else:
        logger.info("No missing values %s", f"({label})" if label else "")

    return missing.reset_index()


def clean_dataset(
    df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    clip_sigma: float = 3.0,
) -> pd.DataFrame:
    """Apply full cleaning pipeline to a dataset."""
    df = standardize_iso3(df)
    df = standardize_year_month(df)

    if numeric_cols:
        # Ensure numeric types
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = clip_outliers(df, numeric_cols, n_sigma=clip_sigma)

    # Drop fully duplicate rows
    n_before = len(df)
    df = df.drop_duplicates()
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        logger.info("Dropped %d duplicate rows", n_dropped)

    report_missingness(df)
    return df

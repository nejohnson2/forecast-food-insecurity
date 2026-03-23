"""Interpolate annual data to monthly for validation targets.

Converts annual FAO PoU and World Bank poverty data to monthly resolution
using cubic spline interpolation. Used ONLY for validation — never as features.
"""

import logging

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

logger = logging.getLogger(__name__)


def interpolate_annual_to_monthly(
    panel: pd.DataFrame,
    annual_cols: list[str] | None = None,
    method: str = "cubic_spline",
) -> pd.DataFrame:
    """Interpolate annual validation targets to monthly resolution.

    Annual values (assigned to July/midpoint) are interpolated to monthly
    using cubic spline, clipped to [0, 100].

    Args:
        panel: Country-month panel with annual columns (mostly NaN)
        annual_cols: Columns to interpolate. Defaults to pou_pct, poverty_headcount.
        method: Interpolation method ('cubic_spline' or 'linear')

    Returns:
        DataFrame with interpolated monthly columns (suffixed _monthly)
    """
    if annual_cols is None:
        annual_cols = ["pou_pct", "poverty_headcount"]

    annual_cols = [c for c in annual_cols if c in panel.columns]
    if not annual_cols:
        logger.warning("No annual columns found for interpolation")
        return panel

    panel = panel.sort_values(["iso3", "year_month"]).copy()

    for col in annual_cols:
        interp_col = f"{col}_monthly"
        panel[interp_col] = np.nan

        for iso3, group in panel.groupby("iso3"):
            # Get non-null annual observations
            mask = group[col].notna()
            if mask.sum() < 2:
                logger.debug("%s: %s has <2 observations, skipping interpolation", iso3, col)
                continue

            # Convert year_month to numeric for interpolation
            dates = group["year_month"].values
            numeric_dates = _year_month_to_numeric(dates)

            known_mask = mask.values
            x_known = numeric_dates[known_mask]
            y_known = group[col].values[known_mask]

            try:
                if method == "cubic_spline" and len(x_known) >= 4:
                    cs = CubicSpline(x_known, y_known, bc_type="natural")
                    y_interp = cs(numeric_dates)
                else:
                    # Linear interpolation fallback
                    y_interp = np.interp(numeric_dates, x_known, y_known)

                # Clip to valid range [0, 100] for percentage values
                y_interp = np.clip(y_interp, 0, 100)

                # Only fill between known data points (no extrapolation)
                extrap_mask = (
                    (numeric_dates < x_known.min()) |
                    (numeric_dates > x_known.max())
                )
                y_interp[extrap_mask] = np.nan

                panel.loc[group.index, interp_col] = y_interp

            except Exception as e:
                logger.warning("Interpolation failed for %s/%s: %s", iso3, col, e)

        n_filled = panel[interp_col].notna().sum()
        logger.info("Interpolated %s → %s: %d monthly values", col, interp_col, n_filled)

    return panel


def _year_month_to_numeric(year_months: np.ndarray) -> np.ndarray:
    """Convert YYYY-MM strings to numeric values (year + month/12)."""
    result = np.zeros(len(year_months), dtype=float)
    for i, ym in enumerate(year_months):
        parts = str(ym).split("-")
        year = int(parts[0])
        month = int(parts[1])
        result[i] = year + (month - 1) / 12.0
    return result

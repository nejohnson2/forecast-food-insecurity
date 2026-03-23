"""Shared publication-ready style for all plots."""

import matplotlib.pyplot as plt
import seaborn as sns

# Publication-quality defaults
STYLE_CONFIG = {
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
}

# Color palettes
COUNTRY_PALETTE = "tab20"
SPLIT_COLORS = {"train": "#2196F3", "val": "#FF9800", "test": "#F44336"}
SCENARIO_COLORS = sns.color_palette("Set2", 10)
RISK_CMAP = "YlOrRd"


def apply_style():
    """Apply publication-ready matplotlib style."""
    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.rcParams.update(STYLE_CONFIG)


def save_figure(fig, path, tight=True):
    """Save figure with consistent settings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight" if tight else None, dpi=300)
    plt.close(fig)

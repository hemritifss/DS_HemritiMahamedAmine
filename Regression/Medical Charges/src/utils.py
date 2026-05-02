"""
utils.py — Global constants, plotting theme, and helper functions.
"""
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ─── CONSTANTS ───────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
SIGNIFICANCE_LEVEL = 0.05

# Paths
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_DIR, "medical-charges.csv")
FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")
MODELS_DIR = os.path.join(PROJECT_DIR, "saved_models")

# Create directories
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ─── COLUMN DEFINITIONS ─────────────────────────────────────────────────────
NUMERIC_COLS = ["age", "bmi", "children", "charges"]
CATEGORICAL_COLS = ["sex", "smoker", "region"]
TARGET = "charges"
FEATURES_ALL = ["age", "sex", "bmi", "children", "smoker", "region"]

# ─── PLOTTING THEME ─────────────────────────────────────────────────────────
# Professional color palette
PALETTE_MAIN = ["#2196F3", "#FF5722", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4"]
PALETTE_BINARY = ["#2196F3", "#FF5722"]
PALETTE_SMOKER = {"yes": "#FF5722", "no": "#2196F3"}
PALETTE_MODELS = {
    "Linear Regression": "#2196F3",
    "Ridge": "#4CAF50",
    "Lasso": "#FF9800",
    "ElasticNet": "#9C27B0",
    "Random Forest": "#00BCD4",
    "XGBoost": "#FF5722",
    "Gradient Boosting": "#E91E63",
    "LightGBM": "#8BC34A",
    "CatBoost": "#3F51B5",
    "SVR": "#795548",
    "Stacking Ensemble": "#F44336",
}


def setup_plot_theme():
    """Configure matplotlib/seaborn for publication-quality plots."""
    plt.rcParams.update({
        "figure.figsize": (12, 7),
        "figure.dpi": 120,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFAFA",
        "axes.edgecolor": "#CCCCCC",
        "axes.labelsize": 13,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.color": "#CCCCCC",
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    })
    sns.set_style("whitegrid")
    sns.set_palette(PALETTE_MAIN)


def save_fig(fig, filename, tight=True):
    """Save a figure to the figures directory."""
    filepath = os.path.join(FIGURES_DIR, filename)
    if tight:
        fig.tight_layout()
    fig.savefig(filepath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  ✅ Saved: figures/{filename}")
    return filepath


def print_section(title, level=1):
    """Print a formatted section header."""
    if level == 1:
        print(f"\n{'='*80}")
        print(f"  {title}")
        print(f"{'='*80}")
    elif level == 2:
        print(f"\n{'─'*60}")
        print(f"  {title}")
        print(f"{'─'*60}")
    else:
        print(f"\n  ▸ {title}")

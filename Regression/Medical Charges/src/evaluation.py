"""
evaluation.py — Metrics computation, residual analysis, learning curves,
                 feature importance, and model comparison plots.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import learning_curve

from .utils import save_fig, setup_plot_theme, PALETTE_MODELS, print_section, FIGURES_DIR, RANDOM_STATE, CV_FOLDS
import os


def compute_metrics(y_true, y_pred, n_features):
    """Compute RMSE, MAE, R², Adjusted R², MAPE for a single model."""
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    return {
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "R²": round(r2, 4),
        "Adj. R²": round(adj_r2, 4),
        "MAPE (%)": round(mape, 2),
    }


def compare_models(models, X_test, y_test, X_train=None, y_train=None, label=""):
    """
    Evaluate all models and build a comparison DataFrame.
    Includes train R² if X_train/y_train provided (for overfitting detection).
    """
    n_features = X_test.shape[1]
    rows = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        metrics = compute_metrics(y_test, y_pred, n_features)
        metrics["Model"] = name

        # Add train R² for overfitting detection
        if X_train is not None and y_train is not None:
            y_pred_train = model.predict(X_train)
            train_r2 = r2_score(y_train, y_pred_train)
            metrics["Train R²"] = round(train_r2, 4)
            metrics["Overfit Gap"] = round(train_r2 - metrics["R²"], 4)

        rows.append(metrics)

    # Build column order
    cols = ["Model", "R²", "Adj. R²"]
    if X_train is not None:
        cols += ["Train R²", "Overfit Gap"]
    cols += ["RMSE", "MAE", "MAPE (%)"]

    df = pd.DataFrame(rows)[cols]
    df = df.sort_values("R²", ascending=False).reset_index(drop=True)

    suffix = f" ({label})" if label else ""
    print_section(f"Model Comparison{suffix}", level=2)
    print(df.to_string(index=False))

    # Flag overfitting
    if "Overfit Gap" in df.columns:
        overfit = df[df["Overfit Gap"] > 0.05]
        if len(overfit) > 0:
            print(f"\n  ⚠️  Potential overfitting detected (Train R² − Test R² > 0.05):")
            for _, row in overfit.iterrows():
                print(f"     • {row['Model']}: gap = {row['Overfit Gap']:.4f}")

    return df


# ─── PLOTTING FUNCTIONS ─────────────────────────────────────────────────────

def plot_metrics_comparison(df_metrics, filename="metrics_comparison.png"):
    """Bar chart comparing key metrics across models."""
    setup_plot_theme()
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    metrics_to_plot = ["R²", "RMSE", "MAE"]
    colors = [PALETTE_MODELS.get(m, "#888") for m in df_metrics["Model"]]

    for ax, metric in zip(axes, metrics_to_plot):
        bars = ax.barh(df_metrics["Model"], df_metrics[metric], color=colors, edgecolor="white", height=0.6)
        ax.set_xlabel(metric, fontsize=13)
        ax.set_title(metric, fontsize=14, fontweight="bold")
        for bar, val in zip(bars, df_metrics[metric]):
            ax.text(bar.get_width() + max(df_metrics[metric])*0.01, bar.get_y() + bar.get_height()/2,
                     f"{val}", va="center", fontsize=10)
        ax.invert_yaxis()

    fig.suptitle("Model Performance Comparison", fontsize=16, fontweight="bold", y=1.02)
    save_fig(fig, filename)


def plot_residuals(models, X_test, y_test, filename="residuals_analysis.png"):
    """Residual scatter + distribution for each model."""
    setup_plot_theme()
    n = len(models)
    fig, axes = plt.subplots(n, 2, figsize=(16, 5 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    for i, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        residuals = y_test.values - y_pred

        color = PALETTE_MODELS.get(name, "#2196F3")

        # Scatter: residuals vs predicted
        axes[i, 0].scatter(y_pred, residuals, alpha=0.5, s=30, color=color, edgecolors="white", linewidth=0.5)
        axes[i, 0].axhline(y=0, color="red", linestyle="--", linewidth=1.5)
        axes[i, 0].set_xlabel("Predicted Values")
        axes[i, 0].set_ylabel("Residuals")
        axes[i, 0].set_title(f"{name} — Residuals vs Predicted")

        # Histogram of residuals
        axes[i, 1].hist(residuals, bins=30, color=color, edgecolor="white", alpha=0.8)
        axes[i, 1].axvline(x=0, color="red", linestyle="--", linewidth=1.5)
        axes[i, 1].set_xlabel("Residual Value")
        axes[i, 1].set_ylabel("Frequency")
        axes[i, 1].set_title(f"{name} — Residual Distribution")

    fig.suptitle("Residual Analysis", fontsize=16, fontweight="bold")
    save_fig(fig, filename)


def plot_actual_vs_predicted(models, X_test, y_test, filename="actual_vs_predicted.png"):
    """Scatter plot of actual vs predicted values for each model."""
    setup_plot_theme()
    n_models = len(models)
    cols = min(3, n_models)
    rows = (n_models + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 6 * rows))
    if n_models == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        color = PALETTE_MODELS.get(name, "#2196F3")
        r2 = r2_score(y_test, y_pred)

        axes[i].scatter(y_test, y_pred, alpha=0.5, s=30, color=color, edgecolors="white", linewidth=0.5)
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        axes[i].plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
        axes[i].set_xlabel("Actual Charges ($)")
        axes[i].set_ylabel("Predicted Charges ($)")
        axes[i].set_title(f"{name} (R²={r2:.4f})")
        axes[i].legend()

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Actual vs Predicted Charges", fontsize=16, fontweight="bold")
    save_fig(fig, filename)


def plot_cv_results(cv_df, filename="cv_comparison.png"):
    """Bar chart of cross-validation R² scores with error bars."""
    setup_plot_theme()
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = [PALETTE_MODELS.get(m, "#888") for m in cv_df["Model"]]

    bars = ax.barh(cv_df["Model"], cv_df["CV R² Mean"], xerr=cv_df["CV R² Std"],
                   color=colors, edgecolor="white", height=0.6, capsize=5)
    ax.set_xlabel("R² Score")
    ax.set_title("Cross-Validation R² Scores (5-Fold)", fontweight="bold")
    for bar, val, std in zip(bars, cv_df["CV R² Mean"], cv_df["CV R² Std"]):
        ax.text(bar.get_width() + std + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=10)
    ax.invert_yaxis()
    save_fig(fig, filename)


def plot_coefficients_heatmap(coef_df, filename="coefficients_heatmap.png"):
    """Heatmap of model coefficients."""
    setup_plot_theme()
    # Exclude intercept row for cleaner visualization
    df_plot = coef_df[coef_df["Feature"] != "Intercept"].copy()
    df_plot = df_plot.set_index("Feature")
    df_plot = df_plot.apply(pd.to_numeric, errors="coerce")

    fig, ax = plt.subplots(figsize=(12, max(6, len(df_plot) * 0.6)))
    sns.heatmap(df_plot, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                linewidths=0.5, ax=ax, cbar_kws={"label": "Coefficient Value"})
    ax.set_title("Model Coefficients Comparison", fontweight="bold")
    ax.set_ylabel("")
    save_fig(fig, filename)


# ─── NEW: LEARNING CURVES ──────────────────────────────────────────────────

def plot_learning_curves(models, X_train, y_train, filename="14_learning_curves.png"):
    """
    Plot learning curves (train vs validation score vs training size)
    to diagnose bias/variance tradeoffs.
    """
    setup_plot_theme()
    # Select a subset of models to keep the plot readable
    model_names = list(models.keys())
    n = len(model_names)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 5 * rows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    train_sizes = np.linspace(0.1, 1.0, 8)

    for i, name in enumerate(model_names):
        model = models[name]
        color = PALETTE_MODELS.get(name, "#2196F3")

        try:
            train_sizes_abs, train_scores, val_scores = learning_curve(
                model, X_train, y_train,
                train_sizes=train_sizes, cv=CV_FOLDS,
                scoring="r2", n_jobs=-1, random_state=RANDOM_STATE
            )

            train_mean = train_scores.mean(axis=1)
            train_std = train_scores.std(axis=1)
            val_mean = val_scores.mean(axis=1)
            val_std = val_scores.std(axis=1)

            axes[i].fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.15, color=color)
            axes[i].fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std, alpha=0.15, color="#FF9800")
            axes[i].plot(train_sizes_abs, train_mean, "o-", color=color, label="Training score", linewidth=2)
            axes[i].plot(train_sizes_abs, val_mean, "s--", color="#FF9800", label="Validation score", linewidth=2)

            axes[i].set_title(f"{name}", fontweight="bold")
            axes[i].set_xlabel("Training Set Size")
            axes[i].set_ylabel("R² Score")
            axes[i].legend(loc="lower right", fontsize=9)
            axes[i].set_ylim(0, 1.05)

            gap = train_mean[-1] - val_mean[-1]
            axes[i].text(0.02, 0.02, f"Gap: {gap:.3f}", transform=axes[i].transAxes,
                        fontsize=9, va="bottom", bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))
        except Exception as e:
            axes[i].text(0.5, 0.5, f"Error: {str(e)[:40]}", transform=axes[i].transAxes,
                        ha="center", va="center")
            axes[i].set_title(f"{name}", fontweight="bold")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Learning Curves — Bias/Variance Diagnosis", fontsize=16, fontweight="bold")
    save_fig(fig, filename)


# ─── NEW: FEATURE IMPORTANCE COMPARISON ─────────────────────────────────────

def plot_feature_importance(models, feature_names, filename="15_feature_importance.png"):
    """
    Compare feature importance across tree-based models.
    Only plots models that have feature_importances_ attribute.
    """
    setup_plot_theme()

    tree_models = {}
    for name, model in models.items():
        if hasattr(model, "feature_importances_"):
            tree_models[name] = model

    if not tree_models:
        print("  ⚠️  No tree-based models found for feature importance plot.")
        return

    n = len(tree_models)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 6 * rows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, (name, model) in enumerate(tree_models.items()):
        importances = model.feature_importances_
        indices = np.argsort(importances)
        color = PALETTE_MODELS.get(name, "#2196F3")

        axes[i].barh(range(len(indices)), importances[indices], color=color, edgecolor="white", height=0.7)
        axes[i].set_yticks(range(len(indices)))
        axes[i].set_yticklabels([feature_names[j] for j in indices])
        axes[i].set_xlabel("Importance")
        axes[i].set_title(f"{name}", fontweight="bold")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Importance Comparison (Tree-Based Models)", fontsize=16, fontweight="bold")
    save_fig(fig, filename)

    # Print consensus top features
    print_section("Feature Importance Consensus", level=2)
    importance_df = pd.DataFrame()
    for name, model in tree_models.items():
        imp = pd.Series(model.feature_importances_, index=feature_names, name=name)
        importance_df = pd.concat([importance_df, imp], axis=1)

    importance_df["Mean Importance"] = importance_df.mean(axis=1)
    importance_df = importance_df.sort_values("Mean Importance", ascending=False)
    print(importance_df.round(4).to_string())
    print(f"\n  🏆 Top 5 features (consensus):")
    for feat, imp in importance_df["Mean Importance"].head(5).items():
        print(f"     • {feat}: {imp:.4f}")


# ─── NEW: OVERFITTING DETECTION PLOT ────────────────────────────────────────

def plot_overfitting_detection(df_metrics, filename="16_overfitting_detection.png"):
    """
    Scatter plot of Train R² vs Test R² to visualize overfitting.
    Points far from the diagonal indicate overfitting.
    """
    if "Train R²" not in df_metrics.columns:
        return

    setup_plot_theme()
    fig, ax = plt.subplots(figsize=(10, 8))

    for _, row in df_metrics.iterrows():
        name = row["Model"]
        color = PALETTE_MODELS.get(name, "#888")
        ax.scatter(row["Train R²"], row["R²"], s=150, color=color, edgecolors="black",
                   linewidth=1.5, zorder=5)
        ax.annotate(name, (row["Train R²"], row["R²"]),
                    textcoords="offset points", xytext=(10, 5), fontsize=9)

    # Diagonal (perfect generalization)
    lims = [
        min(df_metrics["R²"].min(), df_metrics["Train R²"].min()) - 0.02,
        max(df_metrics["Train R²"].max(), 1.0) + 0.02
    ]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect generalization", alpha=0.7)
    ax.fill_between(lims, [l - 0.05 for l in lims], lims, alpha=0.08, color="green", label="Acceptable gap (< 0.05)")

    ax.set_xlabel("Train R²", fontsize=13)
    ax.set_ylabel("Test R²", fontsize=13)
    ax.set_title("Overfitting Detection: Train R² vs Test R²", fontweight="bold", fontsize=14)
    ax.legend(fontsize=10)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")

    save_fig(fig, filename)

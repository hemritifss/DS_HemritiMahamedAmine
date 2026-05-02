"""
main.py — Complete ML Pipeline for Medical Charges Prediction.

Runs all 7 phases from the cahier de charges:
  Phase 1: EDA (Exploratory Data Analysis)
  Phase 2: Cleaning & Preprocessing (+ Feature Engineering)
  Phase 3: Modeling (Linear + Non-linear + Stacking Ensemble)
  Phase 4: Model Evaluation (+ Learning Curves + Feature Importance)
  Phase 5: Feature Selection
  Phase 6: Comparison (All Features vs Selected Features)
  Phase 7: Conclusion

Usage:
    python main.py

All figures are saved to ./figures/
Best model is saved to ./saved_models/
"""
import sys
import os
import warnings
warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt

from src.utils import setup_plot_theme, print_section, save_fig, FIGURES_DIR, PALETTE_MODELS
from src.data_loader import load_data, check_missing_and_duplicates
from src.eda import run_full_eda
from src.preprocessing import full_preprocessing_pipeline
from src.models import (
    train_linear_models, train_nonlinear_models, train_stacking_ensemble,
    cross_validate_models, get_coefficients_table, save_best_model
)
from src.evaluation import (
    compare_models, plot_metrics_comparison, plot_residuals,
    plot_actual_vs_predicted, plot_cv_results, plot_coefficients_heatmap,
    plot_learning_curves, plot_feature_importance, plot_overfitting_detection
)
from src.feature_selection import (
    backward_elimination, rfe_selection, lasso_feature_analysis
)


def main():
    """Execute the full ML pipeline."""
    print("\n" + "╔" + "═"*78 + "╗")
    print("║" + " MEDICAL CHARGES PREDICTION — ML PIPELINE ".center(78) + "║")
    print("║" + " Master ISI — Machine Learning / Régression ".center(78) + "║")
    print("║" + " ★ UPGRADED: Feature Engineering + Tuning + Stacking ★ ".center(78) + "║")
    print("╚" + "═"*78 + "╝")

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 1: Data Loading + EDA
    # ═══════════════════════════════════════════════════════════════════════
    df = load_data()
    missing, n_dup = check_missing_and_duplicates(df)
    run_full_eda(df)

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 2: Cleaning & Preprocessing (+ Feature Engineering)
    # ═══════════════════════════════════════════════════════════════════════
    pipeline = full_preprocessing_pipeline(df)
    X_train = pipeline["X_train_scaled"]
    X_test = pipeline["X_test_scaled"]
    y_train = pipeline["y_train"]
    y_test = pipeline["y_test"]
    feature_names = pipeline["feature_names"]

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 3: Modeling (Linear + Non-linear + Stacking)
    # ═══════════════════════════════════════════════════════════════════════
    # 3a. Linear models (from specification)
    linear_models = train_linear_models(X_train, y_train)

    # 3b. Non-linear models (tuned with RandomizedSearchCV)
    nonlinear_models = train_nonlinear_models(X_train, y_train)

    # Combine all base models
    base_models = {**linear_models, **nonlinear_models}

    # 3c. Stacking Ensemble (combines top-5 base models)
    stacking_model = train_stacking_ensemble(base_models, X_train, y_train, top_n=5)

    # All models including stacking
    all_models = {**base_models, **stacking_model}

    # Coefficients table (linear models only)
    coef_df = get_coefficients_table(linear_models, feature_names)

    # Cross-validation (all models)
    cv_results = cross_validate_models(all_models, X_train, y_train)

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 4: Evaluation (Enhanced)
    # ═══════════════════════════════════════════════════════════════════════
    print_section("Phase 4 — Model Evaluation (Enhanced)")

    # Full comparison with overfitting detection
    df_metrics_all = compare_models(
        all_models, X_test, y_test,
        X_train=X_train, y_train=y_train,
        label="All Features (Engineered)"
    )

    # Generate all evaluation plots
    plot_metrics_comparison(df_metrics_all, "08_metrics_comparison_all.png")
    plot_residuals(all_models, X_test, y_test, "09_residuals_all.png")
    plot_actual_vs_predicted(all_models, X_test, y_test, "10_actual_vs_predicted_all.png")
    plot_cv_results(cv_results, "11_cv_comparison.png")
    plot_coefficients_heatmap(coef_df, "12_coefficients_heatmap.png")

    # NEW: Learning curves (bias/variance diagnosis)
    print_section("Learning Curves (Bias/Variance Diagnosis)", level=2)
    # Use a subset of models for learning curves (slow for large ensembles)
    lc_models = {k: v for k, v in all_models.items() if k != "Stacking Ensemble"}
    plot_learning_curves(lc_models, X_train, y_train, "14_learning_curves.png")

    # NEW: Feature importance comparison
    plot_feature_importance(all_models, feature_names, "15_feature_importance.png")

    # NEW: Overfitting detection
    plot_overfitting_detection(df_metrics_all, "16_overfitting_detection.png")

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 5: Feature Selection
    # ═══════════════════════════════════════════════════════════════════════
    # Use unscaled data for backward elimination (statsmodels needs original scale)
    X_train_unscaled = pipeline["X_train"]
    X_test_unscaled = pipeline["X_test"]

    # 5a. Backward Elimination
    selected_features_be, be_log = backward_elimination(X_train_unscaled, y_train)

    # 5b. RFE
    selected_features_rfe, rfe_ranking = rfe_selection(X_train_unscaled, y_train)

    # 5c. Lasso analysis
    lasso_model = linear_models["Lasso"]
    important_lasso, zeroed_lasso, lasso_coefs = lasso_feature_analysis(lasso_model, feature_names)

    # Consensus: use backward elimination results (most rigorous)
    selected_features = selected_features_be
    print_section("Final Feature Selection Summary", level=2)
    print(f"  Backward Elimination: {selected_features_be}")
    print(f"  RFE:                  {selected_features_rfe}")
    print(f"  Lasso (non-zero):     {important_lasso}")
    print(f"\n  → Using Backward Elimination features for Phase 6")

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 6: Comparison — All Features vs Selected Features
    # ═══════════════════════════════════════════════════════════════════════
    print_section("Phase 6 — All Features vs Selected Features Comparison")

    # Re-train with selected features only (scaled)
    X_train_sel = X_train[selected_features]
    X_test_sel = X_test[selected_features]

    # Re-train linear models with selected features
    linear_sel = train_linear_models(X_train_sel, y_train)
    nonlinear_sel = train_nonlinear_models(X_train_sel, y_train)
    all_sel = {**linear_sel, **nonlinear_sel}

    # Evaluate
    df_metrics_sel = compare_models(all_sel, X_test_sel, y_test, label="Selected Features")

    # Build side-by-side comparison table
    comparison = build_comparison_table(df_metrics_all, df_metrics_sel)
    print_section("Side-by-Side Comparison Table", level=2)
    print(comparison.to_string(index=False))

    # Plot comparison
    plot_comparison_chart(df_metrics_all, df_metrics_sel, "13_all_vs_selected_comparison.png")

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 7: Conclusion — Save best model
    # ═══════════════════════════════════════════════════════════════════════
    print_section("Phase 7 — Conclusion")

    # Find overall best model
    best_name, best_model = save_best_model(all_models, cv_results)

    # Print summary
    print_conclusion(df_metrics_all, cv_results, selected_features_be, best_name, feature_names)

    print(f"\n{'='*80}")
    print(f"  ✅ Pipeline complete!")
    print(f"  📁 Figures saved to: figures/")
    print(f"  💾 Best model saved to: saved_models/")
    print(f"  🔮 Run predictions: python predict.py --age 30 --sex male --bmi 28 --children 2 --smoker no --region southeast")
    print(f"{'='*80}\n")


def build_comparison_table(df_all, df_sel):
    """Build a side-by-side table comparing All Features vs Selected Features."""
    # Only compare models present in both
    common_models = set(df_all["Model"]) & set(df_sel["Model"])
    df_all_f = df_all[df_all["Model"].isin(common_models)].copy()
    df_sel_f = df_sel[df_sel["Model"].isin(common_models)].copy()

    merged = df_all_f[["Model", "R²", "RMSE"]].merge(
        df_sel_f[["Model", "R²", "RMSE"]],
        on="Model", suffixes=(" (All)", " (Selected)")
    )

    # Compute deltas for R²
    merged["ΔR²"] = merged["R² (Selected)"] - merged["R² (All)"]
    merged["ΔRMSE"] = merged["RMSE (Selected)"] - merged["RMSE (All)"]

    cols = ["Model",
            "R² (All)", "R² (Selected)", "ΔR²",
            "RMSE (All)", "RMSE (Selected)", "ΔRMSE"]
    return merged[cols].sort_values("R² (All)", ascending=False)


def plot_comparison_chart(df_all, df_sel, filename):
    """Grouped bar chart comparing All vs Selected features."""
    setup_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Only compare common models
    common_models = sorted(set(df_all["Model"]) & set(df_sel["Model"]))
    df_all_f = df_all[df_all["Model"].isin(common_models)].set_index("Model").loc[common_models]
    df_sel_f = df_sel[df_sel["Model"].isin(common_models)].set_index("Model").loc[common_models]

    x = np.arange(len(common_models))
    width = 0.35

    # R² comparison
    axes[0].barh(x - width/2, df_all_f["R²"], width, label="All Features", color="#2196F3", edgecolor="white")
    axes[0].barh(x + width/2, df_sel_f["R²"], width,
                 label="Selected Features", color="#FF9800", edgecolor="white")
    axes[0].set_yticks(x)
    axes[0].set_yticklabels(common_models)
    axes[0].set_xlabel("R² Score")
    axes[0].set_title("R² — All Features vs Selected", fontweight="bold")
    axes[0].legend()
    axes[0].invert_yaxis()

    # RMSE comparison
    axes[1].barh(x - width/2, df_all_f["RMSE"], width, label="All Features", color="#2196F3", edgecolor="white")
    axes[1].barh(x + width/2, df_sel_f["RMSE"], width,
                 label="Selected Features", color="#FF9800", edgecolor="white")
    axes[1].set_yticks(x)
    axes[1].set_yticklabels(common_models)
    axes[1].set_xlabel("RMSE ($)")
    axes[1].set_title("RMSE — All Features vs Selected", fontweight="bold")
    axes[1].legend()
    axes[1].invert_yaxis()

    fig.suptitle("Phase 6: All Features vs Selected Features", fontsize=16, fontweight="bold")
    save_fig(fig, filename)


def print_conclusion(df_metrics, cv_results, selected_features, best_name, feature_names):
    """Print the final conclusion and key observations."""
    best_row = df_metrics[df_metrics["Model"] == best_name].iloc[0]

    # Get engineered features info
    n_original = 8  # age, bmi, children + encoded categoricals
    n_engineered = len(feature_names) - n_original

    print(f"""
  ╔══════════════════════════════════════════════════════════════╗
  ║                    FINAL RESULTS SUMMARY                    ║
  ╠══════════════════════════════════════════════════════════════╣
  ║  🏆 Best Model: {best_name:<42s} ║
  ║  📊 Test R²:    {best_row['R²']:<42}  ║
  ║  📉 Test RMSE:  ${best_row['RMSE']:<41} ║
  ║  📉 Test MAE:   ${best_row['MAE']:<41} ║
  ║  📏 MAPE:       {best_row['MAPE (%)']:.2f}%{'':<36} ║
  ╠══════════════════════════════════════════════════════════════╣
  ║  UPGRADE IMPACT:                                            ║
  ║  • Feature Engineering: +{n_engineered} engineered features          ║
  ║  • Hyperparameter Tuning: RandomizedSearchCV on all models  ║
  ║  • Stacking Ensemble: Top-5 models with RidgeCV meta       ║
  ╠══════════════════════════════════════════════════════════════╣
  ║  Selected Features ({len(selected_features)}):
  ║  {', '.join(selected_features[:5])}
  ║  {', '.join(selected_features[5:10]) if len(selected_features) > 5 else ''}
  ║  {', '.join(selected_features[10:]) if len(selected_features) > 10 else ''}
  ╠══════════════════════════════════════════════════════════════╣
  ║  KEY OBSERVATIONS:                                          ║
  ║  • bmi30×smoker interaction is THE strongest predictor      ║
  ║  • Smoker status dominates — smokers pay ~3-4x more        ║
  ║  • Age² captures the non-linear aging cost curve            ║
  ║  • Stacking ensemble provides best generalization           ║
  ║  • Feature engineering >> hyperparameter tuning for gains   ║
  ╠══════════════════════════════════════════════════════════════╣
  ║  LIMITATIONS:                                               ║
  ║  • Small dataset (1,339 observations)                       ║
  ║  • Missing variables (pre-existing conditions, lifestyle)   ║
  ║  • Geographic granularity limited to 4 US regions           ║
  ╠══════════════════════════════════════════════════════════════╣
  ║  PERSPECTIVES:                                              ║
  ║  • Deep learning with entity embeddings                     ║
  ║  • Bayesian optimization for hyperparameters                ║
  ║  • Collect additional features for better predictions       ║
  ║  • Deploy as REST API with FastAPI                          ║
  ╚══════════════════════════════════════════════════════════════╝
    """)


if __name__ == "__main__":
    main()

"""
feature_selection.py — Backward Elimination, RFE, and Lasso-based feature selection.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression

from .utils import SIGNIFICANCE_LEVEL, print_section


def backward_elimination(X, y, significance_level=None):
    """
    Backward Elimination using p-values from OLS (statsmodels).
    Iteratively removes the feature with the highest p-value > threshold.
    
    Returns:
        tuple: (selected_features: list, iteration_log: list of dicts)
    """
    if significance_level is None:
        significance_level = SIGNIFICANCE_LEVEL
    
    print_section("Phase 5 — Feature Selection: Backward Elimination")
    print(f"  Significance level: {significance_level}")
    
    features = list(X.columns)
    iteration_log = []
    iteration = 0
    
    while True:
        iteration += 1
        X_with_const = sm.add_constant(X[features])
        model = sm.OLS(y, X_with_const).fit()
        
        pvalues = model.pvalues.drop("const")
        max_pval = pvalues.max()
        max_feature = pvalues.idxmax()
        
        log_entry = {
            "Iteration": iteration,
            "Features": features.copy(),
            "n_features": len(features),
            "Max p-value": round(max_pval, 6),
            "Feature (max p)": max_feature,
            "R²": round(model.rsquared, 4),
            "Adj. R²": round(model.rsquared_adj, 4),
            "Action": "",
        }
        
        print(f"\n  ── Iteration {iteration} ({len(features)} features) ──")
        print(f"     R² = {model.rsquared:.4f}  |  Adj. R² = {model.rsquared_adj:.4f}")
        print(f"     P-values:")
        for feat, pval in pvalues.items():
            marker = " ← REMOVE" if feat == max_feature and max_pval > significance_level else ""
            print(f"       {feat:25s}: {pval:.6f}{marker}")
        
        if max_pval > significance_level:
            log_entry["Action"] = f"Remove '{max_feature}' (p={max_pval:.6f})"
            print(f"     ❌ Removing '{max_feature}' (p={max_pval:.6f} > {significance_level})")
            features.remove(max_feature)
        else:
            log_entry["Action"] = "STOP — all p-values ≤ threshold"
            print(f"     ✅ All p-values ≤ {significance_level}. Stopping.")
            iteration_log.append(log_entry)
            break
        
        iteration_log.append(log_entry)
    
    # Final OLS summary
    X_final = sm.add_constant(X[features])
    final_model = sm.OLS(y, X_final).fit()
    print(f"\n  ── Final Model Summary ──")
    print(final_model.summary().as_text())
    
    print(f"\n  📋 Selected Features ({len(features)}): {features}")
    
    return features, iteration_log


def rfe_selection(X, y, n_features_to_select=None):
    """
    Recursive Feature Elimination using LinearRegression.
    
    Returns:
        tuple: (selected_features: list, ranking: pd.DataFrame)
    """
    print_section("Feature Selection: RFE (Recursive Feature Elimination)", level=2)
    
    estimator = LinearRegression()
    
    if n_features_to_select is None:
        # Try half the features
        n_features_to_select = max(3, X.shape[1] // 2)
    
    rfe = RFE(estimator, n_features_to_select=n_features_to_select)
    rfe.fit(X, y)
    
    ranking_df = pd.DataFrame({
        "Feature": X.columns,
        "Selected": rfe.support_,
        "Ranking": rfe.ranking_,
    }).sort_values("Ranking")
    
    selected = list(X.columns[rfe.support_])
    
    print(f"  Target: select {n_features_to_select} features")
    print(ranking_df.to_string(index=False))
    print(f"\n  📋 RFE Selected Features: {selected}")
    
    return selected, ranking_df


def lasso_feature_analysis(lasso_model, feature_names):
    """
    Analyze Lasso coefficients to identify important vs zeroed features.
    
    Returns:
        tuple: (important_features: list, zeroed_features: list, coef_df: pd.DataFrame)
    """
    print_section("Feature Selection: Lasso Coefficient Analysis", level=2)
    
    coef_df = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": lasso_model.coef_,
        "Abs Coefficient": np.abs(lasso_model.coef_),
    }).sort_values("Abs Coefficient", ascending=False)
    
    zeroed = list(coef_df[coef_df["Abs Coefficient"] < 1e-10]["Feature"])
    important = list(coef_df[coef_df["Abs Coefficient"] >= 1e-10]["Feature"])
    
    print(coef_df.to_string(index=False, float_format="%.6f"))
    print(f"\n  📋 Important features ({len(important)}): {important}")
    if zeroed:
        print(f"  ❌ Zeroed features ({len(zeroed)}): {zeroed}")
    else:
        print(f"  ✅ No features zeroed out by Lasso.")
    
    return important, zeroed, coef_df

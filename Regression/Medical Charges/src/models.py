"""
models.py — Train, tune, compare, ensemble, and serialize regression models.

Includes:
    - 4 linear models (OLS, Ridge, Lasso, ElasticNet)
    - 6 non-linear models (RF, GB, XGBoost, LightGBM, CatBoost, SVR)
    - Hyperparameter tuning via RandomizedSearchCV
    - Stacking Ensemble (meta-learner combining top base models)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet,
    RidgeCV, LassoCV, ElasticNetCV
)
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    StackingRegressor
)
from sklearn.svm import SVR
from sklearn.model_selection import cross_val_score, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import randint, uniform
import joblib
import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from .utils import RANDOM_STATE, CV_FOLDS, MODELS_DIR, print_section

# ─── Optional imports ────────────────────────────────────────────────────────
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False


# ═══════════════════════════════════════════════════════════════════════════════
# LINEAR MODELS
# ═══════════════════════════════════════════════════════════════════════════════

def train_linear_models(X_train, y_train):
    """Train 4 linear models: OLS, Ridge, Lasso, ElasticNet."""
    print_section("Phase 3 — Modeling (Linear Models)", level=1)
    models = {}

    # 1. Linear Regression
    print_section("1. Linear Regression (OLS)", level=3)
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    models["Linear Regression"] = lr
    print(f"     Intercept: {lr.intercept_:.2f}")
    print(f"     R² (train): {lr.score(X_train, y_train):.4f}")

    # 2. Ridge
    print_section("2. Ridge Regression (L2)", level=3)
    ridge_cv = RidgeCV(alphas=np.logspace(-3, 5, 100), cv=CV_FOLDS)
    ridge_cv.fit(X_train, y_train)
    ridge = Ridge(alpha=ridge_cv.alpha_)
    ridge.fit(X_train, y_train)
    models["Ridge"] = ridge
    print(f"     Best α: {ridge_cv.alpha_:.4f}")
    print(f"     R² (train): {ridge.score(X_train, y_train):.4f}")

    # 3. Lasso
    print_section("3. Lasso Regression (L1)", level=3)
    lasso_cv = LassoCV(cv=CV_FOLDS, random_state=RANDOM_STATE, max_iter=10000)
    lasso_cv.fit(X_train, y_train)
    lasso = Lasso(alpha=lasso_cv.alpha_, max_iter=10000)
    lasso.fit(X_train, y_train)
    models["Lasso"] = lasso
    print(f"     Best α: {lasso_cv.alpha_:.4f}")
    print(f"     R² (train): {lasso.score(X_train, y_train):.4f}")
    zero_coefs = X_train.columns[np.abs(lasso.coef_) < 1e-10]
    if len(zero_coefs) > 0:
        print(f"     Zeroed features: {list(zero_coefs)}")

    # 4. ElasticNet
    print_section("4. ElasticNet (L1+L2)", level=3)
    enet_cv = ElasticNetCV(
        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99],
        cv=CV_FOLDS, random_state=RANDOM_STATE, max_iter=10000
    )
    enet_cv.fit(X_train, y_train)
    enet = ElasticNet(alpha=enet_cv.alpha_, l1_ratio=enet_cv.l1_ratio_, max_iter=10000)
    enet.fit(X_train, y_train)
    models["ElasticNet"] = enet
    print(f"     Best α: {enet_cv.alpha_:.4f}, l1_ratio: {enet_cv.l1_ratio_:.4f}")
    print(f"     R² (train): {enet.score(X_train, y_train):.4f}")

    return models


# ═══════════════════════════════════════════════════════════════════════════════
# NON-LINEAR MODELS (with Hyperparameter Tuning)
# ═══════════════════════════════════════════════════════════════════════════════

def _tune_model(estimator, param_distributions, X_train, y_train, name, n_iter=50):
    """Run RandomizedSearchCV and return the best estimator."""
    print(f"     🔧 Tuning {name} with RandomizedSearchCV ({n_iter} iterations, {CV_FOLDS}-fold CV)...")
    search = RandomizedSearchCV(
        estimator,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=CV_FOLDS,
        scoring="r2",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)
    print(f"     ✅ Best CV R²: {search.best_score_:.4f}")
    print(f"     📋 Best params: {search.best_params_}")
    return search.best_estimator_


def train_nonlinear_models(X_train, y_train):
    """Train and tune all non-linear models: RF, GB, XGBoost, LightGBM, CatBoost, SVR."""
    print_section("Phase 3b — Non-Linear Models (with Hyperparameter Tuning)", level=1)
    models = {}

    # ── 5. Random Forest (Tuned) ──
    print_section("5. Random Forest (Tuned)", level=3)
    rf_params = {
        "n_estimators": randint(100, 500),
        "max_depth": randint(5, 25),
        "min_samples_split": randint(2, 15),
        "min_samples_leaf": randint(1, 8),
        "max_features": ["sqrt", "log2", 0.5, 0.7, 0.9, 1.0],
    }
    rf = _tune_model(
        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        rf_params, X_train, y_train, "Random Forest", n_iter=60
    )
    models["Random Forest"] = rf
    print(f"     R² (train): {rf.score(X_train, y_train):.4f}")

    # ── 6. Gradient Boosting (Tuned) ──
    print_section("6. Gradient Boosting (Tuned)", level=3)
    gb_params = {
        "n_estimators": randint(100, 600),
        "max_depth": randint(3, 10),
        "learning_rate": uniform(0.01, 0.29),
        "subsample": uniform(0.6, 0.4),
        "min_samples_split": randint(2, 15),
        "min_samples_leaf": randint(1, 8),
    }
    gb = _tune_model(
        GradientBoostingRegressor(random_state=RANDOM_STATE),
        gb_params, X_train, y_train, "Gradient Boosting", n_iter=60
    )
    models["Gradient Boosting"] = gb
    print(f"     R² (train): {gb.score(X_train, y_train):.4f}")

    # ── 7. XGBoost (Tuned) ──
    if HAS_XGBOOST:
        print_section("7. XGBoost (Tuned)", level=3)
        xgb_params = {
            "n_estimators": randint(100, 600),
            "max_depth": randint(3, 10),
            "learning_rate": uniform(0.01, 0.29),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.5, 0.5),
            "reg_alpha": uniform(0, 1.0),
            "reg_lambda": uniform(0.5, 2.0),
            "min_child_weight": randint(1, 10),
        }
        xgb = _tune_model(
            XGBRegressor(random_state=RANDOM_STATE, verbosity=0, n_jobs=-1),
            xgb_params, X_train, y_train, "XGBoost", n_iter=80
        )
        models["XGBoost"] = xgb
        print(f"     R² (train): {xgb.score(X_train, y_train):.4f}")

    # ── 8. LightGBM (Tuned) ──
    if HAS_LIGHTGBM:
        print_section("8. LightGBM (Tuned)", level=3)
        lgbm_params = {
            "n_estimators": randint(100, 600),
            "max_depth": randint(3, 12),
            "learning_rate": uniform(0.01, 0.29),
            "num_leaves": randint(15, 63),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.5, 0.5),
            "reg_alpha": uniform(0, 1.0),
            "reg_lambda": uniform(0, 1.0),
            "min_child_samples": randint(5, 30),
        }
        lgbm = _tune_model(
            LGBMRegressor(random_state=RANDOM_STATE, verbosity=-1, n_jobs=-1),
            lgbm_params, X_train, y_train, "LightGBM", n_iter=80
        )
        models["LightGBM"] = lgbm
        print(f"     R² (train): {lgbm.score(X_train, y_train):.4f}")

    # ── 9. CatBoost (Tuned) ──
    if HAS_CATBOOST:
        print_section("9. CatBoost (Tuned)", level=3)
        cb_params = {
            "iterations": randint(200, 800),
            "depth": randint(4, 10),
            "learning_rate": uniform(0.01, 0.29),
            "l2_leaf_reg": uniform(1, 9),
            "border_count": randint(32, 255),
        }
        cb = _tune_model(
            CatBoostRegressor(random_state=RANDOM_STATE, verbose=0),
            cb_params, X_train, y_train, "CatBoost", n_iter=60
        )
        models["CatBoost"] = cb
        print(f"     R² (train): {cb.score(X_train, y_train):.4f}")

    # ── 10. SVR (RBF kernel) ──
    print_section("10. SVR (RBF Kernel)", level=3)
    svr_params = {
        "C": uniform(1, 199),
        "epsilon": uniform(0.01, 0.99),
        "gamma": ["scale", "auto"],
    }
    svr = _tune_model(
        SVR(kernel="rbf"),
        svr_params, X_train, y_train, "SVR", n_iter=40
    )
    models["SVR"] = svr
    print(f"     R² (train): {svr.score(X_train, y_train):.4f}")

    return models


# ═══════════════════════════════════════════════════════════════════════════════
# STACKING ENSEMBLE
# ═══════════════════════════════════════════════════════════════════════════════

def train_stacking_ensemble(all_models, X_train, y_train, top_n=5):
    """
    Build a Stacking Ensemble from the top-N base models.
    Uses RidgeCV as the meta-learner to avoid overfitting the meta-layer.

    Returns:
        dict: {"Stacking Ensemble": fitted_stacking_model}
    """
    print_section("Phase 3c — Stacking Ensemble", level=1)

    # Rank models by CV R² on training data
    print("  Evaluating base models for stacking selection...")
    scores = {}
    for name, model in all_models.items():
        cv_r2 = cross_val_score(model, X_train, y_train, cv=CV_FOLDS, scoring="r2")
        scores[name] = cv_r2.mean()
        print(f"     {name:25s} → CV R²: {cv_r2.mean():.4f}")

    # Pick top-N base models
    sorted_models = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_models = sorted_models[:top_n]
    print(f"\n  🏆 Top {top_n} base models for stacking:")
    for name, score in top_models:
        print(f"     • {name} (CV R²: {score:.4f})")

    # Build stacking estimators list
    estimators = [(name.lower().replace(" ", "_"), all_models[name]) for name, _ in top_models]

    # Meta-learner: RidgeCV (robust, prevents overfitting)
    stacking = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 50)),
        cv=CV_FOLDS,
        n_jobs=-1,
        passthrough=False,  # Only use base model predictions, not raw features
    )

    print(f"\n  🔧 Training Stacking Ensemble (this may take a moment)...")
    stacking.fit(X_train, y_train)
    train_r2 = stacking.score(X_train, y_train)
    print(f"  ✅ Stacking Ensemble trained!")
    print(f"     R² (train): {train_r2:.4f}")
    print(f"     Meta-learner α: {stacking.final_estimator_.alpha_:.4f}")

    return {"Stacking Ensemble": stacking}


# ═══════════════════════════════════════════════════════════════════════════════
# CROSS-VALIDATION & UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def cross_validate_models(models, X_train, y_train):
    """K-Fold cross-validation for all models."""
    print_section("Cross-Validation (5-Fold)", level=2)
    rows = []
    for name, model in models.items():
        r2 = cross_val_score(model, X_train, y_train, cv=CV_FOLDS, scoring="r2")
        neg_mse = cross_val_score(model, X_train, y_train, cv=CV_FOLDS, scoring="neg_mean_squared_error")
        rmse = np.sqrt(-neg_mse)
        rows.append({
            "Model": name,
            "CV R² Mean": r2.mean(), "CV R² Std": r2.std(),
            "CV RMSE Mean": rmse.mean(), "CV RMSE Std": rmse.std(),
        })
        print(f"  {name:25s} → R²: {r2.mean():.4f} (±{r2.std():.4f})  |  RMSE: {rmse.mean():.2f}")
    return pd.DataFrame(rows)


def get_coefficients_table(models, feature_names):
    """Coefficient comparison table for linear models."""
    print_section("Model Coefficients", level=2)
    data = {"Feature": list(feature_names)}
    for name, m in models.items():
        if hasattr(m, "coef_"):
            data[name] = m.coef_
    df = pd.DataFrame(data)
    intercepts = {"Feature": "Intercept"}
    for name, m in models.items():
        if hasattr(m, "intercept_"):
            intercepts[name] = m.intercept_
    df = pd.concat([df, pd.DataFrame([intercepts])], ignore_index=True)
    print(df.to_string(index=False, float_format="%.4f"))
    return df


def save_best_model(models, cv_results):
    """Save the best model based on CV R²."""
    best_idx = cv_results["CV R² Mean"].idxmax()
    best_name = cv_results.loc[best_idx, "Model"]
    best_model = models[best_name]
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.joblib"))
    joblib.dump({
        "name": best_name,
        "cv_r2": cv_results.loc[best_idx, "CV R² Mean"],
    }, os.path.join(MODELS_DIR, "model_info.joblib"))
    print(f"\n  🏆 Best Model: {best_name} (CV R²: {cv_results.loc[best_idx, 'CV R² Mean']:.4f})")
    print(f"     Saved to: saved_models/best_model.joblib")
    return best_name, best_model

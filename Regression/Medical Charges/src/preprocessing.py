"""
preprocessing.py — Encoding, feature engineering, scaling, train/test split, and pipeline construction.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

from .utils import (
    RANDOM_STATE, TEST_SIZE, TARGET, CATEGORICAL_COLS,
    MODELS_DIR, print_section
)


def remove_duplicates(df):
    """Remove duplicate rows if any."""
    n_before = len(df)
    df_clean = df.drop_duplicates()
    n_removed = n_before - len(df_clean)
    if n_removed > 0:
        print(f"  🗑️  Removed {n_removed} duplicate rows ({n_before} → {len(df_clean)})")
    else:
        print(f"  ✅ No duplicates to remove.")
    return df_clean


def engineer_features(df):
    """
    Create domain-driven engineered features that capture known
    non-linear relationships in medical insurance pricing.

    New features:
        - age²:          Captures non-linear aging cost curve
        - bmi²:          Captures non-linear BMI effects
        - age × bmi:     Interaction between two main continuous predictors
        - bmi30:         Binary flag for obesity (BMI ≥ 30, clinical threshold)
        - bmi30_smoker:  THE critical interaction — obese smokers cost ~4x more
        - age_group:     Binned age categories (young/middle/senior)
        - log_bmi:       Log-transform of BMI for better linearity
    """
    print_section("Feature Engineering", level=2)
    df_eng = df.copy()

    # ── Polynomial features ──
    df_eng["age_squared"] = df_eng["age"] ** 2
    df_eng["bmi_squared"] = df_eng["bmi"] ** 2
    print(f"  📐 Created: age² (captures non-linear aging cost curve)")
    print(f"  📐 Created: bmi² (captures non-linear BMI effects)")

    # ── Interaction features ──
    df_eng["age_bmi"] = df_eng["age"] * df_eng["bmi"]
    print(f"  🔗 Created: age × bmi (continuous interaction)")

    # ── Obesity flag ──
    df_eng["bmi30"] = (df_eng["bmi"] >= 30).astype(int)
    print(f"  🏥 Created: bmi30 (obesity flag, BMI ≥ 30)")

    # ── THE critical interaction: obese × smoker ──
    smoker_binary = (df_eng["smoker"] == "yes").astype(int)
    df_eng["bmi30_smoker"] = df_eng["bmi30"] * smoker_binary
    print(f"  💥 Created: bmi30 × smoker (CRITICAL interaction — obese smokers cost ~4x more)")

    # ── Log BMI for better linearity ──
    df_eng["log_bmi"] = np.log(df_eng["bmi"])
    print(f"  📊 Created: log(bmi) (improves linearity)")

    # ── Age group (useful for tree models) ──
    df_eng["age_group"] = pd.cut(
        df_eng["age"],
        bins=[0, 30, 45, 100],
        labels=["young", "middle", "senior"]
    )
    print(f"  🎯 Created: age_group (young/middle/senior)")

    n_new = len(df_eng.columns) - len(df.columns)
    print(f"\n  ✅ {n_new} new features engineered → total columns: {len(df_eng.columns)}")

    return df_eng


def encode_features(df):
    """
    Encode categorical variables using One-Hot Encoding.
    Uses drop_first=True to avoid multicollinearity.
    
    Returns:
        pd.DataFrame: Encoded dataframe with all numeric columns.
        dict: Mapping of original to encoded column names.
    """
    print_section("Feature Encoding", level=2)
    
    df_encoded = df.copy()
    encoding_map = {}
    
    # Determine all categorical columns (original + engineered like age_group)
    cat_cols = list(df_encoded.select_dtypes(include=['object', 'category', 'string']).columns)
    
    # One-Hot Encoding for all categorical variables
    # drop_first=True avoids the dummy variable trap (multicollinearity)
    for col in cat_cols:
        unique_vals = df_encoded[col].unique()
        print(f"  📌 {col}: {list(unique_vals)} → One-Hot Encoding (drop_first=True)")
        encoding_map[col] = list(unique_vals)
    
    df_encoded = pd.get_dummies(df_encoded, columns=cat_cols, drop_first=True, dtype=int)
    
    print(f"\n  Columns after encoding ({len(df_encoded.columns)}):")
    print(f"  {list(df_encoded.columns)}")
    
    return df_encoded, encoding_map


def scale_features(X_train, X_test):
    """
    Standardize features using StandardScaler.
    Fit on training data only, transform both train and test.
    
    Returns:
        tuple: (X_train_scaled, X_test_scaled, scaler)
    """
    print_section("Feature Scaling (StandardScaler)", level=2)
    
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    
    # Show scaling parameters
    scale_info = pd.DataFrame({
        "Feature": X_train.columns,
        "Mean (train)": scaler.mean_.round(4),
        "Std (train)": scaler.scale_.round(4),
    })
    print(scale_info.to_string(index=False))
    
    # Save scaler for prediction pipeline
    scaler_path = os.path.join(MODELS_DIR, "scaler.joblib")
    joblib.dump(scaler, scaler_path)
    print(f"\n  ✅ Scaler saved to: saved_models/scaler.joblib")
    
    return X_train_scaled, X_test_scaled, scaler


def split_data(df_encoded):
    """
    Separate features and target, then split into train/test sets.
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test, feature_names)
    """
    print_section("Train/Test Split", level=2)
    
    # Separate features and target
    feature_cols = [c for c in df_encoded.columns if c != TARGET]
    X = df_encoded[feature_cols]
    y = df_encoded[TARGET]
    
    print(f"  Features (X): {X.shape} — {list(X.columns)}")
    print(f"  Target  (y): {y.shape} — '{TARGET}'")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    print(f"\n  Train set: {X_train.shape[0]} samples ({(1-TEST_SIZE)*100:.0f}%)")
    print(f"  Test  set: {X_test.shape[0]} samples ({TEST_SIZE*100:.0f}%)")
    print(f"  Random state: {RANDOM_STATE}")
    
    # Save feature names for prediction pipeline
    feature_names = list(X.columns)
    joblib.dump(feature_names, os.path.join(MODELS_DIR, "feature_names.joblib"))
    
    return X_train, X_test, y_train, y_test, feature_names


def full_preprocessing_pipeline(df):
    """
    Run the complete preprocessing pipeline:
    1. Remove duplicates
    2. Feature engineering (NEW)
    3. Encode features
    4. Split data
    5. Scale features
    
    Returns:
        dict: Contains all processed data and transformers.
    """
    print_section("Phase 2 — Cleaning & Preprocessing")
    
    # Step 1: Remove duplicates
    df_clean = remove_duplicates(df)
    
    # Step 2: Feature engineering (NEW — domain-driven features)
    df_engineered = engineer_features(df_clean)
    
    # Step 3: Encode
    df_encoded, encoding_map = encode_features(df_engineered)
    
    # Step 4: Split
    X_train, X_test, y_train, y_test, feature_names = split_data(df_encoded)
    
    # Step 5: Scale
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # Log-transformed target (for models that benefit from it)
    y_train_log = np.log1p(y_train)
    y_test_log = np.log1p(y_test)
    
    print_section("Target Distribution (Log Transform)", level=2)
    print(f"  Original y_train — mean: ${y_train.mean():,.0f}, std: ${y_train.std():,.0f}, skew: {y_train.skew():.2f}")
    print(f"  Log y_train      — mean: {y_train_log.mean():.3f}, std: {y_train_log.std():.3f}, skew: {y_train_log.skew():.2f}")
    print(f"  → Log transform reduces skewness from {y_train.skew():.2f} to {y_train_log.skew():.2f}")
    
    return {
        "df_clean": df_clean,
        "df_engineered": df_engineered,
        "df_encoded": df_encoded,
        "encoding_map": encoding_map,
        "X_train": X_train,
        "X_test": X_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "y_train_log": y_train_log,
        "y_test_log": y_test_log,
        "feature_names": feature_names,
        "scaler": scaler,
    }

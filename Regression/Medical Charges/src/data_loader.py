"""
data_loader.py — Load, validate, and perform initial inspection of the dataset.
"""
import pandas as pd
from .utils import DATA_PATH, NUMERIC_COLS, CATEGORICAL_COLS, TARGET, print_section


def load_data(path=None):
    """
    Load the medical charges dataset and perform initial validation.
    
    Returns:
        pd.DataFrame: The validated dataset.
    """
    if path is None:
        path = DATA_PATH
    
    print_section("Phase 1 — Data Loading & Initial Inspection")
    
    df = pd.read_csv(path)
    
    # ── Basic Info ────────────────────────────────────────────────────────
    print(f"\n📊 Dataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\n📋 Columns: {list(df.columns)}")
    
    print("\n── First 5 rows ──")
    print(df.head().to_string())
    
    print("\n── Last 5 rows ──")
    print(df.tail().to_string())
    
    print("\n── Data Types ──")
    print(df.dtypes.to_string())
    
    print("\n── Statistical Summary (Numeric) ──")
    print(df.describe().round(2).to_string())
    
    print("\n── Statistical Summary (Categorical) ──")
    print(df.describe(include="object").to_string())
    
    print("\n── Info ──")
    df.info()
    
    # ── Validation ────────────────────────────────────────────────────────
    expected_cols = set(NUMERIC_COLS + CATEGORICAL_COLS)
    actual_cols = set(df.columns)
    assert expected_cols == actual_cols, f"Column mismatch! Expected {expected_cols}, got {actual_cols}"
    
    print(f"\n✅ Dataset loaded and validated successfully.")
    return df


def check_missing_and_duplicates(df):
    """
    Check for missing values and duplicates.
    
    Returns:
        tuple: (missing_counts: pd.Series, n_duplicates: int)
    """
    print_section("Missing Values & Duplicates Check", level=2)
    
    # Missing values
    missing = df.isnull().sum()
    total_missing = missing.sum()
    print(f"\n🔍 Missing values per column:")
    print(missing.to_string())
    print(f"\n   Total missing: {total_missing}")
    
    if total_missing == 0:
        print("   ✅ No missing values found!")
    else:
        print("   ⚠️  Missing values detected — will need imputation.")
    
    # Duplicates
    n_dup = df.duplicated().sum()
    print(f"\n🔍 Duplicate rows: {n_dup}")
    
    if n_dup > 0:
        print(f"   ⚠️  {n_dup} duplicate rows found. Showing first duplicate:")
        print(df[df.duplicated(keep=False)].head(4).to_string())
    else:
        print("   ✅ No duplicate rows found!")
    
    return missing, n_dup

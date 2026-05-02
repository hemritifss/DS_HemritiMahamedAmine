"""
predict.py — CLI tool to predict medical charges using the trained model.

Applies the same feature engineering as the training pipeline.

Usage:
    python predict.py --age 30 --sex male --bmi 28.5 --children 2 --smoker no --region southeast
    python predict.py --interactive
"""
import argparse
import os
import sys
import joblib
import pandas as pd
import numpy as np

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "saved_models")


def load_artifacts():
    """Load the saved model, scaler, and feature names."""
    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    scaler_path = os.path.join(MODELS_DIR, "scaler.joblib")
    features_path = os.path.join(MODELS_DIR, "feature_names.joblib")
    info_path = os.path.join(MODELS_DIR, "model_info.joblib")

    if not os.path.exists(model_path):
        print("❌ No saved model found. Run main.py first to train models.")
        sys.exit(1)

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_names = joblib.load(features_path)
    model_info = joblib.load(info_path) if os.path.exists(info_path) else {}

    return model, scaler, feature_names, model_info


def engineer_features_for_prediction(raw_df):
    """
    Apply the same feature engineering as the training pipeline.
    Must match preprocessing.engineer_features() exactly.
    """
    df = raw_df.copy()

    # Polynomial features
    df["age_squared"] = df["age"] ** 2
    df["bmi_squared"] = df["bmi"] ** 2

    # Interaction features
    df["age_bmi"] = df["age"] * df["bmi"]

    # Obesity flag
    df["bmi30"] = (df["bmi"] >= 30).astype(int)

    # Critical interaction: obese × smoker
    smoker_binary = (df["smoker"] == "yes").astype(int)
    df["bmi30_smoker"] = df["bmi30"] * smoker_binary

    # Log BMI
    df["log_bmi"] = np.log(df["bmi"])

    # Age group
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 30, 45, 100],
        labels=["young", "middle", "senior"]
    )

    return df


def prepare_input(age, sex, bmi, children, smoker, region, feature_names):
    """
    Prepare a single input row with the same encoding as training.
    Applies feature engineering + One-Hot Encoding with drop_first=True.
    """
    # Create raw dataframe
    raw = pd.DataFrame([{
        "age": age, "sex": sex, "bmi": bmi,
        "children": children, "smoker": smoker, "region": region
    }])

    # Apply feature engineering (same as training)
    raw = engineer_features_for_prediction(raw)

    # Determine all categorical columns
    cat_cols = list(raw.select_dtypes(include=['object', 'category', 'string']).columns)

    # One-hot encode (same as preprocessing)
    raw = pd.get_dummies(raw, columns=cat_cols, drop_first=True, dtype=int)

    # Align columns with training features
    for col in feature_names:
        if col not in raw.columns:
            raw[col] = 0
    raw = raw[feature_names]

    return raw


def predict_charges(age, sex, bmi, children, smoker, region):
    """Make a prediction for a single individual."""
    model, scaler, feature_names, model_info = load_artifacts()

    # Prepare input
    X = prepare_input(age, sex, bmi, children, smoker, region, feature_names)

    # Scale
    X_scaled = pd.DataFrame(scaler.transform(X), columns=feature_names)

    # Predict
    prediction = model.predict(X_scaled)[0]

    return prediction, model_info


def interactive_mode():
    """Interactive prediction mode."""
    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║     Medical Charges Prediction — Interactive Mode       ║")
    print("║     ★ Upgraded Model with Feature Engineering ★        ║")
    print("╚══════════════════════════════════════════════════════════╝\n")

    while True:
        try:
            age = int(input("  Age (18-64): "))
            sex = input("  Sex (male/female): ").strip().lower()
            bmi = float(input("  BMI (e.g. 27.5): "))
            children = int(input("  Number of children (0-5): "))
            smoker = input("  Smoker? (yes/no): ").strip().lower()
            region = input("  Region (southwest/southeast/northwest/northeast): ").strip().lower()

            prediction, info = predict_charges(age, sex, bmi, children, smoker, region)

            # Show risk factors
            risk_factors = []
            if smoker == "yes":
                risk_factors.append("🚬 Smoker")
            if bmi >= 30:
                risk_factors.append("⚖️ Obese (BMI≥30)")
            if smoker == "yes" and bmi >= 30:
                risk_factors.append("💥 Obese Smoker (HIGH RISK)")
            if age >= 45:
                risk_factors.append("👴 Senior (age≥45)")

            print(f"\n  ╔═══════════════════════════════════════════╗")
            print(f"  ║  💰 Predicted Charges: ${prediction:,.2f}")
            print(f"  ║  🤖 Model: {info.get('name', 'Unknown')}")
            if risk_factors:
                print(f"  ║  ⚠️  Risk Factors: {', '.join(risk_factors)}")
            print(f"  ╚═══════════════════════════════════════════╝\n")

            again = input("  Predict again? (yes/no): ").strip().lower()
            if again != "yes":
                break
        except (ValueError, KeyboardInterrupt):
            print("\n  Goodbye! 👋")
            break


def main():
    parser = argparse.ArgumentParser(
        description="Predict medical insurance charges for an individual."
    )
    parser.add_argument("--age", type=int, help="Age (18-64)")
    parser.add_argument("--sex", type=str, choices=["male", "female"], help="Sex")
    parser.add_argument("--bmi", type=float, help="BMI (Body Mass Index)")
    parser.add_argument("--children", type=int, help="Number of children (0-5)")
    parser.add_argument("--smoker", type=str, choices=["yes", "no"], help="Smoker status")
    parser.add_argument("--region", type=str,
                        choices=["southwest", "southeast", "northwest", "northeast"],
                        help="US region")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")

    args = parser.parse_args()

    if args.interactive:
        interactive_mode()
    elif all([args.age, args.sex, args.bmi is not None, args.children is not None,
              args.smoker, args.region]):
        prediction, info = predict_charges(
            args.age, args.sex, args.bmi, args.children, args.smoker, args.region
        )
        print(f"\n  ╔═══════════════════════════════════════════════╗")
        print(f"  ║  Input: {args.age}yo {args.sex}, BMI={args.bmi}, "
              f"{args.children} kids, smoker={args.smoker}, {args.region}")
        print(f"  ║  🤖 Model: {info.get('name', 'Unknown')}")
        print(f"  ║  💰 Predicted Charges: ${prediction:,.2f}")
        print(f"  ╚═══════════════════════════════════════════════╝\n")
    else:
        parser.print_help()
        print("\n  💡 Example:")
        print("  python predict.py --age 30 --sex male --bmi 28.5 --children 2 --smoker no --region southeast")
        print("  python predict.py --interactive")


if __name__ == "__main__":
    main()

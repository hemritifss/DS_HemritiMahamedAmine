"""
eda.py — Exploratory Data Analysis: all visualizations and statistical analysis.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .utils import (
    setup_plot_theme, save_fig, print_section,
    NUMERIC_COLS, CATEGORICAL_COLS, TARGET,
    PALETTE_BINARY, PALETTE_SMOKER, PALETTE_MAIN
)


def run_full_eda(df):
    """Run the complete EDA pipeline with all visualizations."""
    setup_plot_theme()
    print_section("Phase 1 — Exploratory Data Analysis (EDA)")

    univariate_numeric(df)
    univariate_categorical(df)
    bivariate_analysis(df)
    multivariate_analysis(df)
    outlier_detection(df)

    print("\n  ✅ EDA complete — all figures saved to figures/")


# ─── UNIVARIATE NUMERIC ─────────────────────────────────────────────────────
def univariate_numeric(df):
    """Histograms + boxplots for each numeric variable."""
    print_section("Univariate Analysis — Numeric Variables", level=2)
    num_cols = [c for c in NUMERIC_COLS]
    fig, axes = plt.subplots(len(num_cols), 2, figsize=(16, 5 * len(num_cols)))

    for i, col in enumerate(num_cols):
        color = PALETTE_MAIN[i % len(PALETTE_MAIN)]
        # Histogram
        axes[i, 0].hist(df[col], bins=35, color=color, edgecolor="white", alpha=0.85)
        axes[i, 0].axvline(df[col].mean(), color="red", linestyle="--", lw=1.5, label=f"Mean: {df[col].mean():.1f}")
        axes[i, 0].axvline(df[col].median(), color="orange", linestyle="--", lw=1.5, label=f"Median: {df[col].median():.1f}")
        axes[i, 0].set_title(f"Distribution of {col}", fontweight="bold")
        axes[i, 0].set_xlabel(col)
        axes[i, 0].set_ylabel("Frequency")
        axes[i, 0].legend(fontsize=9)

        # Boxplot
        bp = axes[i, 1].boxplot(df[col], vert=True, patch_artist=True,
                                boxprops=dict(facecolor=color, alpha=0.7),
                                medianprops=dict(color="red", linewidth=2))
        axes[i, 1].set_title(f"Boxplot of {col}", fontweight="bold")
        axes[i, 1].set_ylabel(col)
        stats = df[col].describe()
        text = f"Mean: {stats['mean']:.1f}\nStd: {stats['std']:.1f}\nMin: {stats['min']:.1f}\nMax: {stats['max']:.1f}"
        axes[i, 1].text(1.15, 0.5, text, transform=axes[i, 1].transAxes, fontsize=10, va="center",
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

    fig.suptitle("Univariate Analysis — Numeric Variables", fontsize=16, fontweight="bold", y=1.01)
    save_fig(fig, "01_univariate_numeric.png")


# ─── UNIVARIATE CATEGORICAL ─────────────────────────────────────────────────
def univariate_categorical(df):
    """Countplots for each categorical variable."""
    print_section("Univariate Analysis — Categorical Variables", level=2)
    fig, axes = plt.subplots(1, len(CATEGORICAL_COLS), figsize=(6 * len(CATEGORICAL_COLS), 5))

    for i, col in enumerate(CATEGORICAL_COLS):
        counts = df[col].value_counts()
        bars = axes[i].bar(counts.index, counts.values, color=PALETTE_MAIN[:len(counts)],
                           edgecolor="white", width=0.6)
        axes[i].set_title(f"Distribution of {col}", fontweight="bold")
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Count")
        for bar, val in zip(bars, counts.values):
            pct = val / len(df) * 100
            axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                         f"{val}\n({pct:.1f}%)", ha="center", fontsize=10)

    fig.suptitle("Univariate Analysis — Categorical Variables", fontsize=16, fontweight="bold")
    save_fig(fig, "02_univariate_categorical.png")


# ─── BIVARIATE ANALYSIS ─────────────────────────────────────────────────────
def bivariate_analysis(df):
    """Relationships between features and target."""
    print_section("Bivariate Analysis", level=2)

    # 1. Age vs Charges (colored by smoker)
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    for smoke_val, color in PALETTE_SMOKER.items():
        mask = df["smoker"] == smoke_val
        axes[0, 0].scatter(df.loc[mask, "age"], df.loc[mask, "charges"],
                           alpha=0.5, s=30, color=color, label=f"Smoker: {smoke_val}", edgecolors="white", lw=0.3)
    axes[0, 0].set_xlabel("Age")
    axes[0, 0].set_ylabel("Charges ($)")
    axes[0, 0].set_title("Age vs Charges (by Smoker Status)", fontweight="bold")
    axes[0, 0].legend()

    # 2. BMI vs Charges (colored by smoker)
    for smoke_val, color in PALETTE_SMOKER.items():
        mask = df["smoker"] == smoke_val
        axes[0, 1].scatter(df.loc[mask, "bmi"], df.loc[mask, "charges"],
                           alpha=0.5, s=30, color=color, label=f"Smoker: {smoke_val}", edgecolors="white", lw=0.3)
    axes[0, 1].set_xlabel("BMI")
    axes[0, 1].set_ylabel("Charges ($)")
    axes[0, 1].set_title("BMI vs Charges (by Smoker Status)", fontweight="bold")
    axes[0, 1].legend()

    # 3. Smoker vs Charges (boxplot)
    smoker_data = [df[df["smoker"] == "no"]["charges"], df[df["smoker"] == "yes"]["charges"]]
    bp = axes[1, 0].boxplot(smoker_data, labels=["Non-Smoker", "Smoker"], patch_artist=True,
                            medianprops=dict(color="red", linewidth=2))
    bp["boxes"][0].set_facecolor(PALETTE_SMOKER["no"])
    bp["boxes"][1].set_facecolor(PALETTE_SMOKER["yes"])
    for box in bp["boxes"]:
        box.set_alpha(0.7)
    axes[1, 0].set_ylabel("Charges ($)")
    axes[1, 0].set_title("Charges Distribution by Smoker Status", fontweight="bold")
    mean_no = df[df["smoker"]=="no"]["charges"].mean()
    mean_yes = df[df["smoker"]=="yes"]["charges"].mean()
    axes[1, 0].text(0.95, 0.95, f"Mean (No): ${mean_no:,.0f}\nMean (Yes): ${mean_yes:,.0f}",
                    transform=axes[1, 0].transAxes, va="top", ha="right", fontsize=10,
                    bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    # 4. Region vs Charges (boxplot)
    regions = df["region"].unique()
    region_data = [df[df["region"] == r]["charges"] for r in sorted(regions)]
    bp2 = axes[1, 1].boxplot(region_data, labels=sorted(regions), patch_artist=True,
                             medianprops=dict(color="red", linewidth=2))
    for j, box in enumerate(bp2["boxes"]):
        box.set_facecolor(PALETTE_MAIN[j])
        box.set_alpha(0.7)
    axes[1, 1].set_ylabel("Charges ($)")
    axes[1, 1].set_title("Charges Distribution by Region", fontweight="bold")

    fig.suptitle("Bivariate Analysis", fontsize=16, fontweight="bold")
    save_fig(fig, "03_bivariate_analysis.png")

    # 5. BMI × Smoker interaction
    fig2, ax2 = plt.subplots(figsize=(14, 7))
    df_temp = df.copy()
    df_temp["bmi_cat"] = pd.cut(df_temp["bmi"], bins=[0, 18.5, 25, 30, 35, 100],
                                labels=["Underweight", "Normal", "Overweight", "Obese I", "Obese II+"])
    grouped = df_temp.groupby(["bmi_cat", "smoker"])["charges"].mean().unstack()
    grouped.plot(kind="bar", ax=ax2, color=[PALETTE_SMOKER["no"], PALETTE_SMOKER["yes"]],
                 edgecolor="white", width=0.7)
    ax2.set_title("BMI × Smoker Interaction Effect on Charges", fontweight="bold", fontsize=14)
    ax2.set_xlabel("BMI Category")
    ax2.set_ylabel("Mean Charges ($)")
    ax2.legend(title="Smoker", labels=["No", "Yes"])
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=0)
    save_fig(fig2, "04_bmi_smoker_interaction.png")

    # Print key observations
    print(f"\n  📊 Key Observations:")
    print(f"     • Smokers pay on average ${mean_yes:,.0f} vs ${mean_no:,.0f} for non-smokers ({mean_yes/mean_no:.1f}x more)")
    print(f"     • Strong BMI × Smoker interaction: obese smokers have dramatically higher charges")
    corr_age = df["age"].corr(df["charges"])
    corr_bmi = df["bmi"].corr(df["charges"])
    print(f"     • Correlation with charges: age={corr_age:.3f}, bmi={corr_bmi:.3f}")


# ─── MULTIVARIATE ANALYSIS ──────────────────────────────────────────────────
def multivariate_analysis(df):
    """Correlation heatmap and pairplot."""
    print_section("Multivariate Analysis", level=2)

    # 1. Correlation Matrix Heatmap
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    print("\n  Correlation Matrix:")
    print(corr.round(3).to_string())

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="RdBu_r", center=0,
                mask=mask, square=True, linewidths=1, ax=ax,
                cbar_kws={"label": "Correlation Coefficient"},
                annot_kws={"size": 12})
    ax.set_title("Correlation Matrix — Numeric Variables", fontweight="bold", fontsize=14)
    save_fig(fig, "05_correlation_heatmap.png")

    # 2. Pairplot colored by smoker
    print("  Generating pairplot (this may take a moment)...")
    g = sns.pairplot(df, hue="smoker", palette=PALETTE_SMOKER,
                     diag_kind="kde", plot_kws={"alpha": 0.5, "s": 20},
                     height=2.5)
    g.figure.suptitle("Pairplot Colored by Smoker Status", y=1.02, fontweight="bold", fontsize=14)
    save_fig(g.figure, "06_pairplot_smoker.png", tight=False)


# ─── OUTLIER DETECTION ──────────────────────────────────────────────────────
def outlier_detection(df):
    """Detect outliers using the IQR method."""
    print_section("Outlier Detection (IQR Method)", level=2)

    num_cols = [c for c in NUMERIC_COLS]
    outlier_summary = []

    fig, axes = plt.subplots(1, len(num_cols), figsize=(5 * len(num_cols), 6))

    for i, col in enumerate(num_cols):
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        n_outliers = len(outliers)
        pct = n_outliers / len(df) * 100

        outlier_summary.append({
            "Variable": col, "Q1": round(Q1, 2), "Q3": round(Q3, 2),
            "IQR": round(IQR, 2), "Lower": round(lower, 2), "Upper": round(upper, 2),
            "# Outliers": n_outliers, "% Outliers": round(pct, 2)
        })

        color = PALETTE_MAIN[i % len(PALETTE_MAIN)]
        bp = axes[i].boxplot(df[col], patch_artist=True,
                             boxprops=dict(facecolor=color, alpha=0.7),
                             medianprops=dict(color="red", linewidth=2),
                             flierprops=dict(marker="o", markerfacecolor="red", markersize=5, alpha=0.5))
        axes[i].set_title(f"{col}\n({n_outliers} outliers, {pct:.1f}%)", fontweight="bold")
        axes[i].set_ylabel(col)

    fig.suptitle("Outlier Detection (IQR Method)", fontsize=16, fontweight="bold")
    save_fig(fig, "07_outlier_detection.png")

    df_summary = pd.DataFrame(outlier_summary)
    print(df_summary.to_string(index=False))

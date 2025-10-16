import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis
import os

sns.set_style("whitegrid")

# Configuration
DATASET_PATH = "datasets/diabetes/diabetes.csv"
OUTPUT_DIR = "data_analysis/results/pima"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    cols_with_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[cols_with_missing] = df[cols_with_missing].replace(0, np.nan)

    for col in cols_with_missing:
        df[col] = df[col].fillna(df[col].median())

    print(f"Data Loaded. Shape: {df.shape}")
    return df


def analyze_distributions(df: pd.DataFrame):
    """
    Analyzes distributions to determine the optimal Quantum Encoding Gate.

    Logic:
    - Low Skewness -> Linear Encoding (RX/RY with x) might work.
    - High Skewness -> Saturation Encoding (Arctan) is required to handle tails.
    """
    print("\n--- Distribution Analysis (Encoding Strategy) ---")
    features = df.drop("Outcome", axis=1)

    stats = []
    for col in features.columns:
        s = skew(features[col])
        k = kurtosis(features[col])
        stats.append(
            {
                "Feature": col,
                "Skewness": s,
                "Kurtosis": k,
                "Recommendation": (
                    "Arctan/Log (Saturation)" if abs(s) > 1 else "Linear/Angle"
                ),
            }
        )

    stats_df = pd.DataFrame(stats)
    print(stats_df)

    stats_df.to_csv(f"{OUTPUT_DIR}/distribution_stats.csv", index=False)

    plt.figure(figsize=(12, 8))
    for i, col in enumerate(features.columns):
        plt.subplot(3, 3, i + 1)
        sns.histplot(features[col], kde=True, color="teal")
        plt.title(f"{col} (Асиметрія: {skew(features[col]):.2f})", fontsize=18)
        plt.ylabel("Кількість", fontsize=14)  # Y-axis label
        plt.xlabel("")
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/distributions.png")
    plt.show()


def analyze_correlations(df: pd.DataFrame):
    """
    Analyzes correlations to determine Quantum Entanglement Topology.

    Logic:
    - High Correlation -> Place these qubits next to each other and apply CNOT/CZ.
    - Low Correlation -> No direct entanglement needed (saves circuit depth).
    """
    print("\n--- Correlation Analysis (Entanglement Topology) ---")
    corr = df.corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        vmin=-1,
        vmax=1,
        annot_kws={"size": 14},
    )
    plt.title("Матриця кореляцій", fontsize=18)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.savefig(f"{OUTPUT_DIR}/correlations.png")
    plt.show()

    print("Strong Correlations (Suggested Entanglement Pairs):")
    features = corr.columns
    pairs = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            val = corr.iloc[i, j]
            if abs(val) > 0.3:  # Threshold for significance
                print(f"  - {features[i]} <--> {features[j]}: {val:.2f}")
                pairs.append((features[i], features[j], val))

    return pairs


def analyze_separability(df: pd.DataFrame):
    """
    Checks linear separability to decide Kernel complexity.
    """
    print("\n--- Separability Analysis ---")
    sns.pairplot(
        df,
        hue="Outcome",
        corner=True,
        palette={0: "blue", 1: "red"},
        plot_kws={"alpha": 0.5},
    )
    plt.suptitle("Pairwise Separability", y=1.02)
    plt.savefig(f"{OUTPUT_DIR}/pairplot.png")
    plt.show()


def suggest_quantum_architecture(df: pd.DataFrame):
    """
    Auto-generates a recommended Quantum Feature Map strategy based on data.
    """
    features = df.drop("Outcome", axis=1)

    max_skew = features.skew().abs().max()
    has_outliers = max_skew > 1.0

    print("\n=== AUTOMATED ARCHITECTURE RECOMMENDATION ===")
    print("1. ENCODING LAYER:")
    if has_outliers:
        print("   -> Detected high skewness (Max: {max_skew:.2f}).")
        print(
            "   -> RECOMMENDATION: Use 'Arctan' or 'Hyperbolic Tangent' encoding to saturate outliers."
        )
        print(
            "   -> AVOID: Standard periodic rotation Rz(x) (will wrap outliers to random phases)."
        )
    else:
        print("   -> Data is relatively Gaussian.")
        print("   -> RECOMMENDATION: Standard Angle Encoding Rz(x) is sufficient.")

    print("\n2. ENTANGLEMENT LAYER:")
    print("   -> Based on correlations, prioritize CNOTs between:")
    corr = df.corr().abs()
    np.fill_diagonal(corr.values, 0)
    pairs = corr.unstack().sort_values(ascending=False).drop_duplicates().head(3)
    for idx, val in pairs.items():
        print(f"      * {idx[0]} and {idx[1]} (Corr: {val:.2f})")

    print("\n3. SCALING:")
    print(
        "   -> RECOMMENDATION: Use 'RobustScaler' instead of 'StandardScaler' due to insulin spikes."
    )


def main():
    df = load_data(DATASET_PATH)
    analyze_distributions(df)
    analyze_correlations(df)
    analyze_separability(df)
    suggest_quantum_architecture(df)


if __name__ == "__main__":
    main()

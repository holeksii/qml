import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis
import os

sns.set_style("whitegrid")

# Configuration
DATASET_PATH = "datasets/pulsar/pulsar.csv"
OUTPUT_DIR = "data_analysis/results/pulsar"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Define column names based on HTRU2 documentation
COLS = [
    "mean_profile",
    "std_profile",
    "excess_kurtosis_profile",
    "skewness_profile",
    "mean_dmsnr",
    "std_dmsnr",
    "excess_kurtosis_dmsnr",
    "skewness_dmsnr",
    "target_class",
]


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    print(f"Data Loaded. Shape: {df.shape}")
    print(f"Class Balance: \n{df['target_class'].value_counts(normalize=True)}")
    return df


def analyze_distributions(df: pd.DataFrame):
    print("\n--- Distribution Analysis (Encoding Strategy) ---")
    features = df.drop("target_class", axis=1)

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
                    "Arctan/Tanh (Saturation)" if abs(s) > 1.5 else "Linear/Angle"
                ),
            }
        )

    stats_df = pd.DataFrame(stats)
    print(stats_df)
    stats_df.to_csv(f"{OUTPUT_DIR}/distribution_stats.csv", index=False)

    plt.figure(figsize=(15, 10))
    for i, col in enumerate(features.columns):
        plt.subplot(3, 3, i + 1)
        sns.histplot(features[col], kde=True, color="teal", bins=30)
        plt.title(f"{col}\nАсиметрія: {skew(features[col]):.2f}", fontsize=18)
        plt.ylabel("Кількість", fontsize=14)  # Y-axis label
        plt.xlabel("")
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/distributions.png")
    plt.close()


def analyze_correlations(df: pd.DataFrame):
    """
    Analyzes correlations to determine Quantum Entanglement Topology.
    """
    print("\n--- Correlation Analysis (Entanglement Topology) ---")
    features = df.drop("target_class", axis=1)
    corr = features.corr()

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
    plt.close()

    print("Strong Correlations (Suggested Entanglement Pairs):")
    # Get pairs with high absolute correlation
    pairs = corr.abs().unstack().sort_values(ascending=False)
    seen = set()

    suggested_pairs = []
    for idx, val in pairs.items():
        if idx[0] == idx[1]:
            continue
        if val < 0.5:
            continue  # Higher threshold for Pulsar data as correlations are naturally strong

        pair_set = frozenset(idx)
        if pair_set not in seen:
            print(f"  - {idx[0]} <--> {idx[1]}: {val:.2f}")
            suggested_pairs.append((idx[0], idx[1], val))
            seen.add(pair_set)

    return suggested_pairs


def analyze_separability(df: pd.DataFrame):
    """
    Checks linear separability.
    """
    print("\n--- Separability Analysis ---")

    if len(df) > 1000:
        plot_df = df.sample(1000, random_state=42)
    else:
        plot_df = df

    sns.pairplot(
        plot_df,
        hue="target_class",
        vars=COLS[:4],
        corner=True,
        palette={0: "gray", 1: "cyan"},
        plot_kws={"alpha": 0.6, "s": 15},
    )
    plt.suptitle("Pairwise Separability (Profile Features)", y=1.02)
    plt.savefig(f"{OUTPUT_DIR}/pairplot_profile.png")
    plt.close()


def suggest_quantum_architecture(df: pd.DataFrame):
    """
    Auto-generates a recommended Quantum Feature Map strategy based on data physics.
    """
    features = df.drop("target_class", axis=1)
    max_skew = features.skew().abs().max()
    max_kurt = features.kurtosis().abs().max()

    print("\n=== AUTOMATED ARCHITECTURE RECOMMENDATION ===")

    print("1. SCALING & OUTLIERS:")
    if max_skew > 2.0 or max_kurt > 3.0:
        print(f"   -> Detected EXTREME skewness (Max: {max_skew:.2f}) or Kurtosis.")
        print(
            "   -> CRITICAL: Use 'RobustScaler' (quantiles) or 'PowerTransformer' (Yeo-Johnson)."
        )
        print(
            "   -> StandardScaler will likely fail to normalize the heavy tails of DM-SNR curves."
        )
    else:
        print("   -> Data is relatively well-behaved. StandardScaler is acceptable.")

    print("\n2. ENCODING LAYER:")
    if max_skew > 1.0:
        print("   -> RECOMMENDATION: 'Arctan' encoding is highly recommended.")
        print(
            "   -> REASON: Pulsar candidates often have values spread over orders of magnitude."
        )
        print(
            "   -> Saturation gates (arctan) prevent high-value inputs from wrapping around the Bloch sphere excessively."
        )

    print("\n3. ENTANGLEMENT LAYER (Topology):")
    print(
        "   -> Based on physics, Integrated Profile stats are linked, and DM-SNR stats are linked."
    )
    print("   -> SUGGESTION: Entangle [Mean, Std] and [Skew, Kurtosis] densely.")

    print("\n4. CLASS IMBALANCE:")
    pos_ratio = df["target_class"].mean()
    if pos_ratio < 0.2:
        print(f"   -> WARNING: Positive class is only {pos_ratio:.1%} of data.")
        print(
            "   -> ACTION: Use Class Weights in SVM (C_pos > C_neg) or SMOTE/Undersampling."
        )


def main():
    df = load_data(DATASET_PATH)
    if not df.empty:
        analyze_distributions(df)
        analyze_correlations(df)
        analyze_separability(df)
        suggest_quantum_architecture(df)


if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import KernelPCA
from sklearn.metrics import silhouette_score
import os
from quantum_kernel import QuantumKernel

DATASET_PATH = "datasets/pulsar/pulsar.csv"
OUTPUT_DIR = "results/pca/pulsar"
GAMMA = 0.05
os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(42)

sns.set_theme(font_scale=1.4)


def load_pulsar_data():
    print(f"Loading Pulsar Dataset from {DATASET_PATH}...")
    df = pd.read_csv(DATASET_PATH)

    target_col = "target_class"
    if target_col not in df.columns:
        df.rename(columns={df.columns[-1]: target_col}, inplace=True)

    df = df.dropna()

    df_sample = df.sample(n=600, random_state=42)

    X = df_sample.drop(target_col, axis=1).values
    y = df_sample[target_col].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y


def run_pca_comparison(X, y):
    print("\n--- Running PCA Comparison ---")
    print("Computing Classical RBF PCA...")
    kpca_c = KernelPCA(
        n_components=2, kernel="rbf", gamma=GAMMA, fit_inverse_transform=True
    )
    X_pca_c = kpca_c.fit_transform(X)

    explained_variance_c = np.var(X_pca_c, axis=0)
    explained_variance_ratio_c = explained_variance_c / np.sum(explained_variance_c)

    sil_c = silhouette_score(X_pca_c, y)
    print(f"Classical Silhouette: {sil_c:.4f}")
    print(
        f"Classical Explained Variance Ratio (Estimated): {explained_variance_ratio_c}"
    )

    print("Computing Quantum PCA (Pulsar Best)...")
    qk = QuantumKernel(
        n_qubits=X.shape[1],
        feature_map="pulsar_hybrid",
        scale_gamma=GAMMA,
        method="fidelity",
    )

    K_quantum = qk(X, use_disk_cache=True)

    kpca_q = KernelPCA(n_components=2, kernel="precomputed")
    X_pca_q = kpca_q.fit_transform(K_quantum)

    explained_variance_q = np.var(X_pca_q, axis=0)
    explained_variance_ratio_q = explained_variance_q / np.sum(explained_variance_q)

    sil_q = silhouette_score(X_pca_q, y)
    print(f"Quantum Silhouette:   {sil_q:.4f}")
    print(f"Quantum Explained Variance Ratio (Estimated): {explained_variance_ratio_q}")

    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    sns.scatterplot(
        x=X_pca_c[:, 0],
        y=X_pca_c[:, 1],
        hue=y,
        palette=["gray", "red"],
        alpha=0.7,
        ax=ax[0],
    )

    var_c_txt = f"Збережена дисперсія: [{explained_variance_ratio_c[0]:.2f}, {explained_variance_ratio_c[1]:.2f}]"
    ax[0].set_title(f"RBF PCA\nКоефіцієнт силуету: {sil_c:.3f}\n{var_c_txt}")
    ax[0].set_xlabel("PC1")
    ax[0].set_ylabel("PC2")

    sns.scatterplot(
        x=X_pca_q[:, 0],
        y=X_pca_q[:, 1],
        hue=y,
        palette=["gray", "red"],
        alpha=0.7,
        ax=ax[1],
    )

    var_q_txt = f"Збережена дисперсія: [{explained_variance_ratio_q[0]:.2f}, {explained_variance_ratio_q[1]:.2f}]"
    ax[1].set_title(f"Quantum PCA\nКоефіцієнт силуету: {sil_q:.3f}\n{var_q_txt}")
    ax[1].set_xlabel("PC1")
    ax[1].set_ylabel("PC2")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/pca_comparison.png")
    plt.show()


if __name__ == "__main__":
    X, y = load_pulsar_data()
    run_pca_comparison(X, y)

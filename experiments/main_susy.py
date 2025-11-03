import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import seaborn as sns


from quantum_kernel import QuantumKernel
from quantum_svc import QuantumSVC


N_SAMPLES = 1000
N_FEATURES = 8
TEST_SIZE = 0.3


def load_susy_dataset():
    """
    Loads the SUSY dataset from UCI Machine Learning Repository.
    """
    print(f"\n--- Loading SUSY Dataset (High Energy Physics) ---")

    url = "/Users/oleksii/Downloads/SUSY.csv.gz"

    print(f"Downloading/Reading first {N_SAMPLES} samples...")
    df = pd.read_csv(url, nrows=N_SAMPLES, header=None)

    y = df.iloc[:, 0].values
    X = df.iloc[:, 1:].values

    print(f"Original Shape: {X.shape}")
    print(f"Class Balance: {np.unique(y, return_counts=True)}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"Reducing dimensions from 18 to {N_FEATURES} via PCA...")
    pca = PCA(n_components=N_FEATURES)
    X_pca = pca.fit_transform(X_scaled)

    minmax = MinMaxScaler(feature_range=(-np.pi, np.pi))
    X_final = minmax.fit_transform(X_pca)

    return X_final, y


def main():
    X, y = load_susy_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=42, stratify=y
    )

    print(f"Training Set: {X_train.shape[0]} samples")
    print(f"Test Set:     {X_test.shape[0]} samples")

    print("\n--- Training Classical SVM (RBF) ---")
    clf_c = SVC(kernel="rbf", C=1.0, gamma="scale")
    clf_c.fit(X_train, y_train)
    y_pred_c = clf_c.predict(X_test)
    acc_c = accuracy_score(y_test, y_pred_c)
    print(f"Classical Accuracy: {acc_c:.4f}")

    target_gamma = 0.6
    print(f"\n--- Training Quantum Deep Kernel (Gamma={target_gamma}) ---")

    qk = QuantumKernel(
        n_qubits=N_FEATURES,
        feature_map="pima_deep",
        device="lightning.qubit",
        scale_gamma=target_gamma,
    )

    clf_q = QuantumSVC(quantum_kernel=qk, C=1.0)
    clf_q.fit(X_train, y_train)
    y_pred_q = clf_q.predict(X_test)
    acc_q = accuracy_score(y_test, y_pred_q)
    print(f"Quantum Accuracy:   {acc_q:.4f}")

    print("\n--- FINAL COMPARISON ---")
    print(
        classification_report(y_test, y_pred_q, target_names=["Background", "Signal"])
    )

    correct_c = np.sum(y_pred_c == y_test)
    correct_q = np.sum(y_pred_q == y_test)
    diff = correct_q - correct_c

    print(f"\nRaw Difference:")
    print(f"Classical Correct: {correct_c} / {len(y_test)}")
    print(f"Quantum Correct:   {correct_q} / {len(y_test)}")
    print(f"Quantum Edge:      +{diff} samples")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    sns.heatmap(
        confusion_matrix(y_test, y_pred_c),
        annot=True,
        fmt="d",
        cmap="Greys",
        ax=ax[0],
        cbar=False,
    )
    ax[0].set_title(f"Classical RBF (Acc: {acc_c:.3f})")

    sns.heatmap(
        confusion_matrix(y_test, y_pred_q),
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax[1],
        cbar=False,
    )
    ax[1].set_title(f"Quantum Deep (Acc: {acc_q:.3f})")

    plt.suptitle(f"SUSY Particle Classification (Test Size: {len(y_test)})")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

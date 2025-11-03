import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns

from quantum_kernel import QuantumKernel
from quantum_svc import QuantumSVC


N_SAMPLES = 432
TEST_SIZE = 0.3


def load_monk2_dataset():
    """
    Loads the MONK-2 Dataset.
    This dataset is famous in AI history for breaking standard learning algorithms
    that rely on linear separability or smooth distances (like RBF).
    """
    print(f"\n--- Loading UCI MONK-2 Dataset (Logic/Parity) ---")

    url = "data/monks/data.csv"

    try:
        df = pd.read_csv(url, sep=" ", header=None, skipinitialspace=True)
        df = df.iloc[:, 1:8]
    except:
        print("Error downloading dataset.")
        return None, None

    y = df.iloc[:, 0].values
    X = df.iloc[:, 1:].values

    print(f"Original Shape: {X.shape} (6 Categorical Features)")
    print(f"Class Balance: {np.unique(y, return_counts=True)}")

    X_final = (X - 1) * (np.pi / 3.0)

    return X_final, y


def main():
    X, y = load_monk2_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=42, stratify=y
    )

    print(f"Training Set: {X_train.shape[0]} samples")
    print(f"Test Set:     {X_test.shape[0]} samples")

    print("\n--- Training Classical SVM (RBF) ---")
    clf_c = SVC(kernel="rbf", C=10.0, gamma="scale")
    clf_c.fit(X_train, y_train)
    y_pred_c = clf_c.predict(X_test)
    acc_c = accuracy_score(y_test, y_pred_c)
    print(f"Classical Accuracy: {acc_c:.4f}")

    print(f"\n--- Training Quantum Havlicek (Parity-Aware) ---")

    qk = QuantumKernel(
        n_qubits=6,
        feature_map="havlicek",
        device="lightning.qubit",
        scale_gamma=2.0,
    )

    clf_q = QuantumSVC(quantum_kernel=qk, C=10.0)
    clf_q.fit(X_train, y_train)
    y_pred_q = clf_q.predict(X_test)
    acc_q = accuracy_score(y_test, y_pred_q)
    print(f"Quantum Accuracy:   {acc_q:.4f}")

    print(f"\n--- MONK-2 LOGIC CHALLENGE ---")
    print(f"Classical RBF: {acc_c:.4f}")
    print(f"Quantum ZZ:    {acc_q:.4f}")

    diff = acc_q - acc_c
    print(f"Improvement:   {diff*100:.1f}%")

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
    ax[1].set_title(f"Quantum Havlicek (Acc: {acc_q:.3f})")

    plt.suptitle("Solving Logical Parity (MONK-2 Dataset)")
    plt.show()


if __name__ == "__main__":
    main()

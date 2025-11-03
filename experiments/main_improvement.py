import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import RFE
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report


from quantum_kernel import QuantumKernel
from quantum_svc import QuantumSVC


def kernel_alignment(K, y):
    """
    Computes Kernel-Target Alignment (KTA).
    K: Kernel Matrix
    y: Label vector (-1, 1)

    Theory:
    KTA measures the cosine similarity between the Kernel Matrix K
    and the ideal label matrix y*y.T.
    Higher KTA usually implies better generalization.
    """
    y_ = np.where(y == 0, -1, 1)
    K_target = np.outer(y_, y_)

    inner_product = np.sum(K * K_target)
    norm_K = np.linalg.norm(K)
    norm_target = np.linalg.norm(K_target)

    return inner_product / (norm_K * norm_target)


def load_sonar_advanced():
    print("\n--- Loading UCI Sonar (Advanced Preprocessing) ---")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/connectionist-bench/sonar/sonar.all-data"
    df = pd.read_csv(url, header=None)
    y = df.iloc[:, -1].apply(lambda x: 1 if x == "M" else 0).values
    X = df.iloc[:, :-1].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Selecting Top 8 Features via RFE (Recursive Feature Elimination)...")
    selector = RFE(estimator=SVC(kernel="linear"), n_features_to_select=8, step=1)
    X_selected = selector.fit_transform(X_scaled, y)

    minmax = MinMaxScaler(feature_range=(-np.pi, np.pi))
    X_final = minmax.fit_transform(X_selected)

    return X_final, y


def find_best_gamma(X_train, y_train, feature_map="pima_deep"):
    """
    Optimizes scale_gamma by maximizing Kernel Alignment on Training Data.
    This avoids 'peeking' at the test set (which grid search sometimes does).
    """
    print(f"Optimizing Gamma via Kernel Alignment for {feature_map}...")

    best_gamma = 1.0
    best_kta = -1.0

    gammas = np.linspace(0.1, 2, 20)

    for g in gammas:
        qk = QuantumKernel(
            n_qubits=X_train.shape[1], feature_map=feature_map, scale_gamma=g
        )
        K_train = qk(X_train)
        kta = kernel_alignment(K_train, y_train)
        print(f"Gamma: {g} -> KTA: {kta:.4f}")

        if kta > best_kta:
            best_kta = kta
            best_gamma = g

    print(f"Best Gamma Found: {best_gamma} (Alignment: {best_kta:.4f})")
    return best_gamma


def main():
    X, y = load_sonar_advanced()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    print("\nTraining Classical RBF...")
    clf_c = SVC(kernel="rbf", C=1.0)
    clf_c.fit(X_train, y_train)
    acc_c = accuracy_score(y_test, clf_c.predict(X_test))

    best_gamma = find_best_gamma(X_train, y_train, feature_map="pima_deep")

    print(f"\nTraining Quantum Deep Kernel (Gamma={best_gamma})...")
    qk_deep = QuantumKernel(n_qubits=8, feature_map="pima_deep", scale_gamma=best_gamma)
    clf_q = QuantumSVC(quantum_kernel=qk_deep, C=1.0)
    clf_q.fit(X_train, y_train)
    acc_q = accuracy_score(y_test, clf_q.predict(X_test))

    print("\n--- FINAL ADVANCED COMPARISON ---")
    print(f"Classical RBF (RFE): {acc_c:.4f}")
    print(f"Quantum Deep (RFE):  {acc_q:.4f}")

    plt.figure(figsize=(6, 4))
    plt.bar(["Classical RBF", "Quantum Deep"], [acc_c, acc_q], color=["gray", "blue"])
    plt.ylim(0.5, 1.0)
    plt.ylabel("Accuracy")
    plt.title("RFE + Deep Quantum Kernel Improvement")
    plt.grid(axis="y", alpha=0.3)
    plt.show()


if __name__ == "__main__":
    main()

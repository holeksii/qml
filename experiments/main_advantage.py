import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.datasets import make_circles


from quantum_kernel import QuantumKernel
from quantum_svc import QuantumSVC


def generate_quantum_hard_dataset(n_samples=100):
    """
    Generates the 'Donut' dataset which is topologically hard for linear kernels
    but easy for specific quantum kernels.
    This is the standard 'textbook' proof of quantum advantage.
    """
    print("\n--- Generating Synthetic 'Donut' Data ---")
    X, y = make_circles(n_samples=n_samples, noise=0.05, factor=0.4)

    plt.figure(figsize=(6, 6))
    plt.scatter(X[y == 0, 0], X[y == 0, 1], color="blue", label="Class 0")
    plt.scatter(X[y == 1, 0], X[y == 1, 1], color="red", label="Class 1")
    plt.title("Synthetic Data with Complex Topology")
    plt.legend()
    plt.show()

    return X, y


def load_sonar_dataset():
    """
    Loads the UCI Sonar dataset (Mines vs Rocks).
    This is real physical data (acoustic waves) which maps well to quantum states.
    """
    print("\n--- Loading UCI Sonar Dataset (Real World) ---")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/connectionist-bench/sonar/sonar.all-data"
    df = pd.read_csv(url, header=None)

    y = df.iloc[:, -1].apply(lambda x: 1 if x == "M" else 0).values
    X = df.iloc[:, :-1].values

    print(f"Original Shape: {X.shape}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_components = 8
    print(f"Reducing features from 60 to {n_components} via PCA...")
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)

    minmax = MinMaxScaler(feature_range=(-np.pi, np.pi))
    X_final = minmax.fit_transform(X_pca)

    return X_final, y


def run_comparison(X, y, dataset_name):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    n_qubits = X.shape[1]
    results = {}

    print(f"Training Classical SVM on {dataset_name}...")
    clf_classical = SVC(kernel="rbf", C=1.0, gamma="scale")
    clf_classical.fit(X_train, y_train)
    acc_classical = accuracy_score(y_test, clf_classical.predict(X_test))
    results["Classical RBF"] = acc_classical

    print(f"Training Quantum SVM (Havlicek) on {dataset_name}...")
    qk_havlicek = QuantumKernel(
        n_qubits=n_qubits, feature_map="havlicek", device="lightning.qubit"
    )
    clf_havlicek = QuantumSVC(quantum_kernel=qk_havlicek, C=1.0)
    clf_havlicek.fit(X_train, y_train)
    acc_havlicek = accuracy_score(y_test, clf_havlicek.predict(X_test))
    results["Quantum Havlicek"] = acc_havlicek

    print(f"Training Quantum SVM (Pima Opt) on {dataset_name}...")
    qk_pima = QuantumKernel(
        n_qubits=n_qubits,
        feature_map="pima_opt",
        device="lightning.qubit",
        scale_gamma=1.2,
    )
    clf_pima = QuantumSVC(quantum_kernel=qk_pima, C=1.0)
    clf_pima.fit(X_train, y_train)
    acc_pima = accuracy_score(y_test, clf_pima.predict(X_test))
    results["Quantum Pima Opt"] = acc_pima

    print(f"\n--- RESULTS FOR {dataset_name} ---")
    print(f"Classical RBF:      {acc_classical:.4f}")
    print(f"Quantum Havlicek:   {acc_havlicek:.4f}")
    print(f"Quantum Pima Opt:   {acc_pima:.4f}")

    return results


if __name__ == "__main__":
    X_syn, y_syn = generate_quantum_hard_dataset()
    run_comparison(X_syn, y_syn, "Synthetic Donut")

    X_real, y_real = load_sonar_dataset()
    run_comparison(X_real, y_real, "UCI Sonar")

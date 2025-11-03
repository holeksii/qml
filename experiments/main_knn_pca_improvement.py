import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import RFE
from sklearn.svm import SVC
from sklearn.decomposition import KernelPCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, silhouette_score


from quantum_kernel import QuantumKernel


DATASET_URL = "datasets/sonar/data.csv"
N_FEATURES = 8
GAMMA = 0.7


def load_sonar_data():
    print(f"Loading Sonar Dataset...")
    df = pd.read_csv(DATASET_URL, header=None)
    y = df.iloc[:, -1].apply(lambda x: 1 if x == "M" else 0).values
    X = df.iloc[:, :-1].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    selector = RFE(
        estimator=SVC(kernel="linear"), n_features_to_select=N_FEATURES, step=1
    )
    X_selected = selector.fit_transform(X_scaled, y)

    minmax = MinMaxScaler(feature_range=(-np.pi, np.pi))
    X_final = minmax.fit_transform(X_selected)

    return X_final, y


def run_pca_comparison(X, y, qk):
    """
    Compares Kernel PCA (RBF vs Quantum).
    Visualizes the 2D projection.
    """
    print("\n--- Running PCA Comparison ---")

    kpca_c = KernelPCA(n_components=2, kernel="rbf", gamma=1.0 / N_FEATURES)
    X_pca_c = kpca_c.fit_transform(X)
    sil_c = silhouette_score(X_pca_c, y)
    print(f"Classical PCA Silhouette Score: {sil_c:.4f}")

    print("Computing Quantum Kernel Matrix...")
    K_quantum = qk(X)

    kpca_q = KernelPCA(n_components=2, kernel="precomputed")
    X_pca_q = kpca_q.fit_transform(K_quantum)
    sil_q = silhouette_score(X_pca_q, y)
    print(f"Quantum PCA Silhouette Score:   {sil_q:.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    ax[0].scatter(
        X_pca_c[y == 0, 0], X_pca_c[y == 0, 1], c="blue", label="Rock", alpha=0.7
    )
    ax[0].scatter(
        X_pca_c[y == 1, 0], X_pca_c[y == 1, 1], c="red", label="Mine", alpha=0.7
    )
    ax[0].set_title(f"Classical RBF PCA (Silhouette: {sil_c:.3f})")
    ax[0].legend()

    ax[1].scatter(
        X_pca_q[y == 0, 0], X_pca_q[y == 0, 1], c="blue", label="Rock", alpha=0.7
    )
    ax[1].scatter(
        X_pca_q[y == 1, 0], X_pca_q[y == 1, 1], c="red", label="Mine", alpha=0.7
    )
    ax[1].set_title(f"Deep Quantum PCA (Silhouette: {sil_q:.3f})")
    ax[1].legend()

    plt.show()


def run_knn_comparison(X, y, qk):
    """
    Compares KNN (Euclidean vs Quantum Distance).
    Quantum Distance = sqrt(2 * (1 - Kernel_Fidelity))
    """
    print("\n--- Running KNN Comparison ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    knn_c = KNeighborsClassifier(n_neighbors=3, metric="euclidean")
    knn_c.fit(X_train, y_train)
    acc_c = knn_c.score(X_test, y_test)
    print(f"Classical KNN (Euclidean) Accuracy: {acc_c:.4f}")

    print("Computing Train/Test Kernel Matrices for KNN...")

    K_train = qk(X_train)
    K_test = qk(X_test, X_train)

    y_pred_q = []
    k = 3

    for i in range(len(X_test)):
        similarities = K_test[i]
        neighbor_indices = np.argsort(similarities)[-k:]

        neighbor_labels = y_train[neighbor_indices]
        prediction = 1 if np.sum(neighbor_labels) > k / 2 else 0
        y_pred_q.append(prediction)

    acc_q = accuracy_score(y_test, y_pred_q)
    print(f"Quantum KNN (Fidelity) Accuracy:    {acc_q:.4f}")

    plt.figure(figsize=(6, 5))
    plt.bar(["Classical KNN", "Quantum KNN"], [acc_c, acc_q], color=["gray", "purple"])
    plt.ylim(0.5, 1.0)
    plt.ylabel("Accuracy")
    plt.title("KNN Performance (Sonar Dataset)")
    plt.text(0, acc_c, f"{acc_c:.4f}", ha="center", va="bottom")
    plt.text(1, acc_q, f"{acc_q:.4f}", ha="center", va="bottom")
    plt.show()


def main():
    X, y = load_sonar_data()

    qk = QuantumKernel(
        n_qubits=N_FEATURES,
        feature_map="pima_deep",
        device="lightning.qubit",
        scale_gamma=GAMMA,
    )

    run_pca_comparison(X, y, qk)
    run_knn_comparison(X, y, qk)


if __name__ == "__main__":
    main()

from sklearn.svm import SVC
import matplotlib.pyplot as plt


class QuantumSVC(SVC):
    """Scikit-Learn SVC wrapper that accepts a precomputed QuantumKernel.

    Notes:
    - Keeps scikit-learn API compatibility.
    - Uses a precomputed kernel matrix from the provided quantum kernel callable.
    """

    def __init__(self, quantum_kernel, C=1.0, probability=True):
        """Initialize the QuantumSVC.

        Args:
            quantum_kernel: Instance providing a callable (X[, X2]) -> kernel matrix
            C: Regularization parameter
            probability: Whether to enable probability estimates (required for ROC curves)
        """
        super().__init__(kernel="precomputed", C=C, probability=probability)
        self.quantum_kernel = quantum_kernel
        self.X_train_cache = None

    def fit(self, X, y):
        """Compute the training kernel matrix and fit the SVC."""
        print(
            f"Computing Training Kernel Matrix with {self.quantum_kernel.feature_map_name} map..."
        )
        self.X_train_cache = X
        kernel_matrix = self.quantum_kernel(X)
        super().fit(kernel_matrix, y)
        return self

    def predict(self, X):
        """Predict labels for new data using the precomputed kernel."""
        kernel_matrix = self.quantum_kernel(X, self.X_train_cache)
        return super().predict(kernel_matrix)

    def predict_proba(self, X):
        """Return class probabilities using the precomputed kernel."""
        kernel_matrix = self.quantum_kernel(X, self.X_train_cache)
        return super().predict_proba(kernel_matrix)


def plot_decision_boundaries(model, X, y, title="Decision Boundary"):
    """
    Visualizes the decision boundary (Projected to 2D via PCA if needed).
    Useful for Chapter 3 of your thesis.
    """
    if X.shape[1] > 2:
        print("Reducing dimensions to 2D for visualization...")
        from sklearn.decomposition import PCA

        pca = PCA(n_components=2)
        X_vis = pca.fit_transform(X)
    else:
        X_vis = X

    plt.figure(figsize=(8, 6))
    plt.scatter(
        X_vis[:, 0], X_vis[:, 1], c=y, cmap=plt.cm.coolwarm, s=30, edgecolors="k"
    )
    plt.title(title)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.grid(True, alpha=0.3)
    return plt

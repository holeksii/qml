import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns

from quantum_kernel import QuantumKernel
from quantum_svc import QuantumSVC, plot_decision_boundaries

DATASET_PATH = "datasets/diabetes/diabetes.csv"
TEST_SIZE = 0.2
RANDOM_STATE = 42
USE_PCA = True
N_COMPONENTS = 4


def load_and_preprocess_data():
    """
    Loads the Pima Diabetes dataset and prepares it for QML.
    """
    print(f"Loading dataset from {DATASET_PATH}...")
    try:
        df = pd.read_csv(DATASET_PATH)
    except FileNotFoundError:
        print("Warning: Dataset not found. Generating dummy data for testing...")
        from sklearn.datasets import load_breast_cancer

        data = load_breast_cancer()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df["Outcome"] = data.target
        df = df.iloc[:, :9]

    X = df.drop("Outcome", axis=1).values
    y = df["Outcome"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if USE_PCA:
        print(f"Applying PCA to reduce features from {X.shape[1]} to {N_COMPONENTS}...")
        pca = PCA(n_components=N_COMPONENTS)
        X_processed = pca.fit_transform(X_scaled)
    else:
        X_processed = X_scaled

    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print(f"Data prepared. Training shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    """
    Trains and evaluates a single model.
    """
    print(f"\n--- Training {name} ---")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc:.4f}")
    print(f"Classification Report for {name}:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix: {name}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.show()

    return model


def main():
    X_train, X_test, y_train, y_test = load_and_preprocess_data()

    n_qubits = X_train.shape[1]

    models = {}

    models["Classical SVM (RBF)"] = SVC(kernel="rbf", C=1.0, gamma="scale")

    qk_havlicek = QuantumKernel(
        n_qubits=n_qubits,
        feature_map="havlicek",
        device="lightning.qubit",
        scale_gamma=1.0,
    )
    models["Quantum SVM (Havlicek)"] = QuantumSVC(quantum_kernel=qk_havlicek, C=1.0)

    qk_custom = QuantumKernel(
        n_qubits=n_qubits, feature_map="custom", device="lightning.qubit"
    )
    models["Quantum SVM (Custom)"] = QuantumSVC(quantum_kernel=qk_custom, C=1.0)

    qk_pima = QuantumKernel(
        n_qubits=n_qubits, feature_map="pima_opt", device="lightning.qubit"
    )
    models["Quantum SVM (Pima Optimized)"] = QuantumSVC(quantum_kernel=qk_pima, C=1.0)

    trained_models = {}
    for name, model in models.items():
        trained_models[name] = evaluate_model(
            name, model, X_train, X_test, y_train, y_test
        )

    print("\nGenerating Decision Boundary Visualization for Quantum Custom Model...")
    plot_decision_boundaries(
        trained_models["Quantum SVM (Custom)"],
        X_train,
        y_train,
        title="Decision Boundary: Quantum SVM (Custom)",
    )
    plt.show()


if __name__ == "__main__":
    main()

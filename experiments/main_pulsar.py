import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import seaborn as sns

from quantum_kernel import QuantumKernel
from quantum_svc import QuantumSVC

N_SAMPLES = 2000
TEST_SIZE = 0.3


def load_pulsar_dataset():
    print(f"\n--- Loading HTRU2 Pulsar Dataset ---")
    url = "data/pulsar/pulsar.csv"
    try:
        df = pd.read_csv(url)
        df = df.sample(n=N_SAMPLES, random_state=42).reset_index(drop=True)
    except:
        print("Error downloading.")
        return None, None

    y = df.iloc[:, -1].values
    X = df.iloc[:, :-1].values

    print("\nCalculating Feature Correlations (Validation of Grouping Hypothesis)...")
    corr_matrix = pd.DataFrame(X).corr()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    minmax = MinMaxScaler(feature_range=(-np.pi, np.pi))
    X_final = minmax.fit_transform(X_scaled)

    return X_final, y, corr_matrix


def main():
    X, y, corr_matrix = load_pulsar_dataset()

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, cmap="coolwarm", annot=False)
    plt.title("Feature Correlation Matrix (Evidence for Grouping)")
    plt.show()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=42, stratify=y
    )

    print("\n--- Training Classical SVM (RBF) ---")
    clf_c = SVC(kernel="rbf", C=10.0, gamma="scale")
    clf_c.fit(X_train, y_train)
    acc_c = accuracy_score(y_test, clf_c.predict(X_test))
    print(f"Classical Accuracy: {acc_c:.4f}")

    print("\n--- Training Quantum Deep (Linear Topology) ---")
    qk_linear = QuantumKernel(n_qubits=8, feature_map="pima_deep", scale_gamma=0.8)
    clf_linear = QuantumSVC(quantum_kernel=qk_linear, C=10.0)
    clf_linear.fit(X_train, y_train)
    acc_linear = accuracy_score(y_test, clf_linear.predict(X_test))
    print(f"Quantum Linear Acc: {acc_linear:.4f}")

    print("\n--- Training Quantum Physics-Aware (Structured Topology) ---")
    qk_physics = QuantumKernel(n_qubits=8, feature_map="pulsar", scale_gamma=0.8)
    clf_physics = QuantumSVC(quantum_kernel=qk_physics, C=10.0)
    clf_physics.fit(X_train, y_train)
    acc_physics = accuracy_score(y_test, clf_physics.predict(X_test))
    print(f"Quantum Physics Acc: {acc_physics:.4f}")

    print("\n--- FINAL RESULTS ---")
    print(f"Classical RBF:    {acc_c:.4f}")
    print(f"Quantum Linear:   {acc_linear:.4f}")
    print(f"Quantum Physics:  {acc_physics:.4f}")

    improvements = [acc_c, acc_linear, acc_physics]
    labels = ["Classical", "Q-Linear", "Q-Physics"]

    plt.figure(figsize=(6, 5))
    bars = plt.bar(labels, improvements, color=["gray", "blue", "green"])
    plt.ylim(0.95, 1.0)
    plt.ylabel("Accuracy")
    plt.title("Impact of Physics-Informed Topology")

    for bar, acc in zip(bars, improvements):
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            yval,
            f"{acc:.4f}",
            ha="center",
            va="bottom",
        )

    plt.show()


if __name__ == "__main__":
    main()

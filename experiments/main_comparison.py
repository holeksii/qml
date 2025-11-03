import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import RFE
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
    confusion_matrix,
)
import seaborn as sns

from quantum_kernel import QuantumKernel
from quantum_svc import QuantumSVC


def kernel_alignment(K, y):
    """
    Computes Kernel-Target Alignment (KTA).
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


def get_metrics(y_true, y_pred, model_name):
    """
    Extracts weighted metrics for plotting.
    """
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted"
    )
    return {
        "Model": model_name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
    }


def main():
    X, y = load_sonar_advanced()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    print("\nTraining Classical RBF...")
    clf_c = SVC(kernel="rbf", C=1.0)
    clf_c.fit(X_train, y_train)
    y_pred_c = clf_c.predict(X_test)
    metrics_c = get_metrics(y_test, y_pred_c, "Classical RBF")

    print("Classical RBF Report:")
    print(classification_report(y_test, y_pred_c))

    target_gamma = 0.7
    print(f"\nTraining Quantum Deep Kernel (Gamma={target_gamma})...")

    qk_deep = QuantumKernel(
        n_qubits=8, feature_map="pima_deep", scale_gamma=target_gamma
    )
    clf_q = QuantumSVC(quantum_kernel=qk_deep, C=1.0)
    clf_q.fit(X_train, y_train)
    y_pred_q = clf_q.predict(X_test)
    metrics_q = get_metrics(y_test, y_pred_q, "Quantum Deep")

    print("Quantum Deep Report:")
    print(classification_report(y_test, y_pred_q))

    df_metrics = pd.DataFrame([metrics_c, metrics_q])

    print("\n--- FINAL ADVANCED COMPARISON TABLE ---")
    print(df_metrics.round(4))

    df_melted = df_metrics.melt(id_vars="Model", var_name="Metric", value_name="Score")

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=df_melted, x="Metric", y="Score", hue="Model", palette=["gray", "blue"]
    )
    plt.ylim(0.6, 1.0)
    plt.title(f"Model Performance Comparison (Sonar Dataset, Gamma={target_gamma})")
    plt.grid(axis="y", alpha=0.3)
    plt.legend(loc="lower right")
    plt.show()

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    cm_c = confusion_matrix(y_test, y_pred_c)
    sns.heatmap(cm_c, annot=True, fmt="d", cmap="Greys", ax=ax[0], cbar=False)
    ax[0].set_title("Classical RBF")
    ax[0].set_ylabel("True Label")
    ax[0].set_xlabel("Predicted Label")

    cm_q = confusion_matrix(y_test, y_pred_q)
    sns.heatmap(cm_q, annot=True, fmt="d", cmap="Blues", ax=ax[1], cbar=False)
    ax[1].set_title("Quantum Deep Kernel")
    ax[1].set_ylabel("True Label")
    ax[1].set_xlabel("Predicted Label")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

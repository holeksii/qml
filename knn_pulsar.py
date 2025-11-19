import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
    auc,
)
import os

from quantum_distance import QuantumDistance


DATASET_PATH = "datasets/pulsar/pulsar.csv"
TEST_SIZE = 0.25
RANDOM_STATE = 42
TRAIN_SUBSET_SIZE = 4000
OUTPUT_DIR = "results/knn/pulsar"
os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(RANDOM_STATE)

sns.set_theme(font_scale=2)


def load_pulsar_data():
    print(f"Loading Pulsar Dataset from {DATASET_PATH}...")
    df = pd.read_csv(DATASET_PATH)

    target_col = "target_class"
    if target_col not in df.columns:
        df.rename(columns={df.columns[-1]: target_col}, inplace=True)

    df = df.dropna()
    X = df.drop(target_col, axis=1).values
    y = df[target_col].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"Data Loaded. Shape: {X.shape}")
    if len(X) > TRAIN_SUBSET_SIZE:
        print(
            "Subsampling dataset to 1000 samples for feasible Quantum Kernel computation..."
        )
        indices = np.random.choice(len(X), TRAIN_SUBSET_SIZE, replace=False)
        X_scaled = X_scaled[indices]
        y = y[indices]

    return X_scaled, y


def evaluate_knn_model(X_train, y_train, X_test, y_test, k, metric, model_name="KNN"):
    print(f"\n--- Training {model_name} (k={k}) ---")

    knn = KNeighborsClassifier(n_neighbors=k, metric=metric, algorithm="brute")

    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    try:
        y_prob = knn.predict_proba(X_test)[:, 1]
    except AttributeError:
        y_prob = y_pred

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted"
    )

    try:
        _, rec_class1, _, _ = precision_recall_fscore_support(
            y_test, y_pred, average=None, labels=[0, 1]
        )
        sensitivity = rec_class1[1]
    except IndexError:
        sensitivity = 0.0

    try:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
    except ValueError:
        roc_auc = 0.0
        fpr, tpr = None, None

    print(f"Accuracy: {acc:.4f}")
    print(f"Recall (Pulsar): {sensitivity:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"\nClassification Report for {model_name}:")
    print(classification_report(y_test, y_pred, target_names=["Noise", "Pulsar"]))

    return {
        "name": model_name,
        "accuracy": acc,
        "f1": f1,
        "recall_pulsar": sensitivity,
        "roc_auc": roc_auc,
        "fpr": fpr,
        "tpr": tpr,
        "cm": confusion_matrix(y_test, y_pred),
    }


def plot_results(results_list):
    sns.set_style("whitegrid")

    metrics_df = pd.DataFrame(
        [
            {
                "Model": r["name"],
                "Accuracy": r["accuracy"],
                "Recall (Pulsar)": r["recall_pulsar"],
                "ROC AUC": r["roc_auc"],
            }
            for r in results_list
        ]
    )
    df_melted = metrics_df.melt(id_vars="Model", var_name="Metric", value_name="Score")

    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_melted, x="Metric", y="Score", hue="Model", palette="viridis")
    plt.ylim(0.0, 1.0)
    plt.title("KNN Performance Comparison: Pulsar Detection")
    plt.legend(loc="lower right")
    plt.savefig(f"{OUTPUT_DIR}/metrics_comparison.png")
    plt.show()

    plt.figure(figsize=(8, 6))
    for r in results_list:
        if r["fpr"] is not None:
            plt.plot(
                r["fpr"],
                r["tpr"],
                lw=2,
                label=f'{r["name"]} (AUC = {r["roc_auc"]:.2f})',
            )
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.savefig(f"{OUTPUT_DIR}/roc_curves.png")
    plt.show()

    num_models = len(results_list)
    fig, axes = plt.subplots(1, num_models, figsize=(6 * num_models, 5))
    if num_models == 1:
        axes = [axes]

    for i, r in enumerate(results_list):
        sns.heatmap(
            r["cm"],
            annot=True,
            fmt="d",
            cmap=sns.light_palette("teal", as_cmap=True),
            ax=axes[i],
        )
        axes[i].set_title(f'{r["name"]}')
        axes[i].set_ylabel("Істинний клас")
        axes[i].set_xlabel("Прогнозований клас")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrices.png")
    plt.show()


def main():
    X, y = load_pulsar_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    n_qubits = X.shape[1]
    k_neighbors = 5
    results = []

    results.append(
        evaluate_knn_model(
            X_train,
            y_train,
            X_test,
            y_test,
            k=k_neighbors,
            metric="euclidean",
            model_name="KNN Euclidean",
        )
    )

    qd_hybrid = QuantumDistance(
        n_qubits=n_qubits,
        feature_map="pulsar_hybrid",
        method="fidelity",
        scale_gamma=0.8,
    )

    results.append(
        evaluate_knn_model(
            X_train,
            y_train,
            X_test,
            y_test,
            k=k_neighbors,
            metric=qd_hybrid,
            model_name="Quantum KNN (Pulsar)",
        )
    )

    qd_havlicek = QuantumDistance(
        n_qubits=n_qubits, feature_map="havlicek", method="fidelity", scale_gamma=1.0
    )

    results.append(
        evaluate_knn_model(
            X_train,
            y_train,
            X_test,
            y_test,
            k=k_neighbors,
            metric=qd_havlicek,
            model_name="Quantum KNN (Havlicek)",
        )
    )

    plot_results(results)


if __name__ == "__main__":
    main()

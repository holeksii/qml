import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from sklearn.utils import resample
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
    auc,
)
import os
from quantum_kernel import QuantumKernel
from quantum_svc import QuantumSVC

DATASET_PATH = "datasets/pulsar/pulsar.csv"
OUTPUT_DIR = "results/svm/pulsar"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(font_scale=2)


TRAIN_SUBSET_SIZE = 800
TEST_SIZE = 0.25
RANDOM_STATE = 42


def load_pulsar_data():
    """
    Loads Pulsar dataset, applies RobustScaler (critical for outliers),
    and creates a BALANCED training set for Quantum Kernels while keeping
    the TEST set realistic (imbalanced).
    """
    print(f"Loading Pulsar Dataset from {DATASET_PATH}...")

    # Standard HTRU2 Column Names
    cols = [
        "mean_profile",
        "std_profile",
        "ex_kurt_profile",
        "skew_profile",
        "mean_dmsnr",
        "std_dmsnr",
        "ex_kurt_dmsnr",
        "skew_dmsnr",
        "target_class",
    ]

    df = pd.read_csv(DATASET_PATH)
    df.columns = cols

    X = df.drop("target_class", axis=1).values
    y = df["target_class"].values

    print(f"Original Data Shape: {X.shape}")
    print(f"Class Balance: {np.mean(y):.2%} Positive")

    X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    train_df = pd.DataFrame(X_train_scaled, columns=cols[:-1])
    train_df["target"] = y_train_raw

    df_neg = train_df[train_df.target == 0]
    df_pos = train_df[train_df.target == 1]

    n_samples = min(len(df_pos), TRAIN_SUBSET_SIZE // 2)

    df_neg_bal = resample(
        df_neg, replace=False, n_samples=n_samples, random_state=RANDOM_STATE
    )
    df_pos_bal = resample(
        df_pos, replace=False, n_samples=n_samples, random_state=RANDOM_STATE
    )

    df_train_bal = pd.concat([df_neg_bal, df_pos_bal])

    X_train_bal = df_train_bal.drop("target", axis=1).values
    y_train_bal = df_train_bal["target"].values

    print(f"Quantum Training Set (Balanced): {X_train_bal.shape}")
    print(f"Test Set (Full/Imbalanced): {X_test_scaled.shape}")

    return X_train_bal, y_train_bal, X_test_scaled, y_test


def evaluate_model(model, X_train, y_train, X_test, y_test, model_name):
    print(f"\n--- Training {model_name} ---")

    model.fit(X_train, y_train)

    if len(X_test) > 1000:
        X_eval = X_test[:1000]
        y_eval = y_test[:1000]
    else:
        X_eval = X_test
        y_eval = y_test

    y_pred = model.predict(X_eval)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_eval)[:, 1]
    else:
        y_prob = model.decision_function(X_eval)

    acc = accuracy_score(y_eval, y_pred)
    _, _, f1, _ = precision_recall_fscore_support(y_eval, y_pred, average="weighted")

    _, rec_class1, _, _ = precision_recall_fscore_support(
        y_eval, y_pred, average=None, labels=[0, 1]
    )
    sensitivity = rec_class1[1]

    fpr, tpr, _ = roc_curve(y_eval, y_prob)
    roc_auc = auc(fpr, tpr)

    print(f"Accuracy: {acc:.4f}")
    print(f"Recall (Pulsar): {sensitivity:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")

    print(f"\nClassification Report for {model_name}:")
    print(classification_report(y_eval, y_pred, target_names=["Noise", "Pulsar"]))

    return {
        "name": model_name,
        "accuracy": acc,
        "f1": f1,
        "recall_pulsar": sensitivity,
        "roc_auc": roc_auc,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "fpr": fpr,
        "tpr": tpr,
        "cm": confusion_matrix(y_eval, y_pred),
    }


def plot_results(results_list):
    sns.set_style("whitegrid")

    metrics_df = pd.DataFrame(
        [
            {
                "Модель": r["name"],
                "Точність": r["accuracy"],
                "Повнота (Pulsar)": r["recall_pulsar"],
                "ROC AUC": r["roc_auc"],
            }
            for r in results_list
        ]
    )

    df_melted = metrics_df.melt(
        id_vars="Модель", var_name="Метрика", value_name="Оцінка"
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_melted, x="Метрика", y="Оцінка", hue="Модель", palette="magma")
    plt.ylim(0.0, 1.1)
    plt.title("Порівняння моделей: Виявлення пульсарів (HTRU2)")
    plt.legend(title="Модель", loc="lower right")
    plt.xlabel("Метрика")
    plt.ylabel("Оцінка")
    plt.savefig(f"{OUTPUT_DIR}/pulsar_metrics.png")
    plt.show()

    plt.figure(figsize=(8, 6))
    for r in results_list:
        plt.plot(
            r["fpr"], r["tpr"], lw=2, label=f'{r["name"]} (AUC = {r["roc_auc"]:.2f})'
        )
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")

    plt.xlabel("Хибнопозитивна частка (FPR)")
    plt.ylabel("Істиннопозитивна частка (TPR)")
    plt.title("ROC-криві: Pulsar vs Noise")
    plt.legend(title="Модель", loc="lower right")
    plt.savefig(f"{OUTPUT_DIR}/pulsar_roc.png")
    plt.show()

    fig, axes = plt.subplots(1, len(results_list), figsize=(18, 5))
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
    plt.savefig(f"{OUTPUT_DIR}/pulsar_conf_matrix.png")
    plt.show()


def main():
    X_train, y_train, X_test, y_test = load_pulsar_data()

    n_qubits = X_train.shape[1]
    results = []

    clf_rbf = SVC(kernel="rbf", C=0.7, probability=True, class_weight="balanced")
    results.append(evaluate_model(clf_rbf, X_train, y_train, X_test, y_test, "RBF"))

    qk_havlicek = QuantumKernel(
        n_qubits=n_qubits, feature_map="havlicek", scale_gamma=0.5
    )
    clf_havlicek = QuantumSVC(quantum_kernel=qk_havlicek, C=1.0, probability=True)
    results.append(
        evaluate_model(
            clf_havlicek, X_train, y_train, X_test, y_test, "Quantum Havlicek"
        )
    )

    qk_pulsar = QuantumKernel(
        n_qubits=n_qubits,
        feature_map="pulsar_hybrid",
        scale_gamma=0.05,
    )
    clf_pulsar = QuantumSVC(quantum_kernel=qk_pulsar, C=10, probability=True)
    results.append(
        evaluate_model(clf_pulsar, X_train, y_train, X_test, y_test, "Quantum Pulsar")
    )

    plot_results(results)


if __name__ == "__main__":
    main()

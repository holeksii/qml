import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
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

DATASET_PATH = "datasets/diabetes/diabetes.csv"
TEST_SIZE = 0.25
RANDOM_STATE = 42
OUTPUT_DIR = "results/svm/pima"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(font_scale=2)


def load_pima_data():
    print(f"Loading Pima Dataset from {DATASET_PATH}...")

    cols = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
        "Outcome",
    ]

    df = pd.read_csv(DATASET_PATH)

    cols_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[cols_missing] = df[cols_missing].replace(0, np.nan)
    for col in cols_missing:
        df[col] = df[col].fillna(df[col].median())

    X = df.drop("Outcome", axis=1).values
    y = df["Outcome"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"Data Loaded. Shape: {X.shape}")
    return X_scaled, y


def evaluate_model(model, X_train, y_train, X_test, y_test, model_name):
    print(f"\n--- Training {model_name} ---")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted"
    )

    _, rec_class1, _, _ = precision_recall_fscore_support(
        y_test, y_pred, average=None, labels=[0, 1]
    )
    sensitivity = rec_class1[1]

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    print(f"Accuracy: {acc:.4f}")
    print(f"Recall (Diabetes): {sensitivity:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")

    print(f"\nClassification Report for {model_name}:")
    print(classification_report(y_test, y_pred, target_names=["Healthy", "Diabetes"]))

    return {
        "name": model_name,
        "accuracy": acc,
        "f1": f1,
        "recall_diabetes": sensitivity,
        "roc_auc": roc_auc,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "fpr": fpr,
        "tpr": tpr,
        "cm": confusion_matrix(y_test, y_pred),
    }


def plot_results(results_list):
    sns.set_style("whitegrid")

    metrics_df = pd.DataFrame(
        [
            {
                "Модель": r["name"],
                "Точність": r["accuracy"],
                "Повнота (Діабет)": r["recall_diabetes"],
                "ROC AUC": r["roc_auc"],
            }
            for r in results_list
        ]
    )

    df_melted = metrics_df.melt(
        id_vars="Модель", var_name="Метрика", value_name="Оцінка"
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=df_melted, x="Метрика", y="Оцінка", hue="Модель", palette="viridis"
    )
    plt.ylim(0.0, 1.0)
    plt.title("Порівняння метрик: Pima Indians Diabetes")
    plt.legend(title="Модель", loc="lower right")
    plt.xlabel("Метрика")
    plt.ylabel("Оцінка")
    plt.savefig(f"{OUTPUT_DIR}/metrics_comparison.png")
    plt.show()

    # ROC CURVES
    plt.figure(figsize=(8, 6))
    for r in results_list:
        plt.plot(
            r["fpr"], r["tpr"], lw=2, label=f'{r["name"]} (AUC = {r["roc_auc"]:.2f})'
        )
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Хибнопозитивна частка (FPR)")
    plt.ylabel("Істиннопозитивна частка (TPR)")
    plt.title("Порівняння ROC-кривих")
    plt.legend(title="Модель", loc="lower right")
    plt.savefig(f"{OUTPUT_DIR}/roc_curves.png")
    plt.show()

    # CONFUSION MATRICES
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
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
    X, y = load_pima_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    n_qubits = X.shape[1]
    results = []

    clf_rbf = SVC(kernel="rbf", C=1.0, probability=True)
    results.append(evaluate_model(clf_rbf, X_train, y_train, X_test, y_test, "RBF"))

    qk_havlicek = QuantumKernel(
        n_qubits=n_qubits, feature_map="havlicek", scale_gamma=0.8
    )
    clf_havlicek = QuantumSVC(quantum_kernel=qk_havlicek, C=1.6, probability=True)
    results.append(
        evaluate_model(
            clf_havlicek, X_train, y_train, X_test, y_test, "Quantum Havlicek"
        )
    )

    qk_opt = QuantumKernel(
        n_qubits=n_qubits,
        feature_map="pima_opt",
        scale_gamma=0.1,
    )
    clf_best = QuantumSVC(quantum_kernel=qk_opt, C=1, probability=True)
    results.append(
        evaluate_model(clf_best, X_train, y_train, X_test, y_test, "Quantum Optimized")
    )

    qk_best = QuantumKernel(
        n_qubits=n_qubits,
        feature_map="pima_best",
        scale_gamma=0.3,
    )
    clf_best = QuantumSVC(quantum_kernel=qk_best, C=3.1, probability=True)
    results.append(
        evaluate_model(clf_best, X_train, y_train, X_test, y_test, "Quantum Best")
    )

    plot_results(results)


if __name__ == "__main__":
    main()

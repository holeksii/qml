import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from quantum_kernel import QuantumKernel

# CONFIG
DATASET_PATH = "datasets/diabetes/diabetes.csv"
TEST_SIZE = 0.25
RANDOM_STATE = 42

BEST_GAMMA = 0.1
FEATURE_MAP = "pima_deep"

C_VALUES = np.linspace(0.01, 10.1, 99)


def load_data():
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

    return X_scaled, y


def tune_c_parameter(X_train, y_train):
    print(f"\n--- Tuning SVM Regularization (C) for Gamma={BEST_GAMMA} ---")
    print(f"Feature Map: {FEATURE_MAP}")

    n_qubits = X_train.shape[1]
    qk = QuantumKernel(
        n_qubits=n_qubits, feature_map=FEATURE_MAP, scale_gamma=BEST_GAMMA
    )

    K_train = qk(
        X_train,
        use_disk_cache=True,
        file_name=f"kernel_cache/{FEATURE_MAP}/gamma_{BEST_GAMMA}.npy",
    )

    results = []

    for c in C_VALUES:
        clf = SVC(kernel="precomputed", C=c)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        scores = cross_val_score(clf, K_train, y_train, cv=cv, scoring="accuracy")

        avg_acc = scores.mean()
        std_acc = scores.std()

        print(f"  C={c:<6} | CV Acc: {avg_acc:.4f} (+/- {std_acc:.4f})")

        results.append({"C": c, "Accuracy": avg_acc, "Std": std_acc})

    return pd.DataFrame(results)


def main():
    X, y = load_data()

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    df_results = tune_c_parameter(X_train, y_train)

    best_row = df_results.loc[df_results["Accuracy"].idxmax()]
    print("\n--- C TUNING COMPLETE ---")
    print(f"Best C: {best_row['C']} (Accuracy: {best_row['Accuracy']:.4f})")

    plt.figure(figsize=(10, 6))

    plt.errorbar(
        df_results["C"],
        df_results["Accuracy"],
        yerr=df_results["Std"],
        fmt="-o",
        capsize=5,
        color="purple",
        label="CV Accuracy",
    )

    plt.xscale("log")
    plt.title(f"SVM Regularization Tuning (Gamma={BEST_GAMMA})")
    plt.xlabel("Regularization Parameter C (Log Scale)")
    plt.ylabel("Cross-Validation Accuracy")
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend()

    os.makedirs("svm_pima_results", exist_ok=True)
    plt.savefig("svm_pima_results/c_tuning.png")
    plt.show()


if __name__ == "__main__":
    main()

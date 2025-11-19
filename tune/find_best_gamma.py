import pandas as pd
import numpy as np
import sys
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from quantum_kernel import QuantumKernel

# CONFIG
DATASET_PATH = "datasets/diabetes/diabetes.csv"
TEST_SIZE = 0.25
RANDOM_STATE = 42
GAMMAS_TO_TEST = [0.1, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]

FEATURE_MAP = "pima_best"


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
    df = pd.read_csv(DATASET_PATH, names=cols)

    cols_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[cols_missing] = df[cols_missing].replace(0, np.nan)
    for col in cols_missing:
        df[col] = df[col].fillna(df[col].median())

    X = df.drop("Outcome", axis=1).values
    y = df["Outcome"].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y


def kernel_alignment(K, y):
    y_ = np.where(y == 0, -1, 1)
    K_target = np.outer(y_, y_)
    inner_product = np.sum(K * K_target)
    norm_K = np.linalg.norm(K)
    norm_target = np.linalg.norm(K_target)
    return inner_product / (norm_K * norm_target)


def tune_gamma(X_train, y_train):
    print(f"\n--- Tuning Scale Gamma for '{FEATURE_MAP}' ---")
    print(f"Testing Gammas: {GAMMAS_TO_TEST}")

    results = []
    n_qubits = X_train.shape[1]

    for gamma in GAMMAS_TO_TEST:
        print(f"\nEvaluating Gamma = {gamma}...")
        qk = QuantumKernel(
            n_qubits=n_qubits, feature_map=FEATURE_MAP, scale_gamma=gamma
        )

        K_train = qk(
            X_train,
            use_disk_cache=True,
            file_name=f"kernel_cache/{FEATURE_MAP}/gamma_{gamma}.npy",
        )

        kta = kernel_alignment(K_train, y_train)

        clf = SVC(kernel="precomputed", C=1.0)
        cv_scores = cross_val_score(clf, K_train, y_train, cv=3)
        avg_acc = cv_scores.mean()

        print(f"  -> KTA: {kta:.4f} | CV Accuracy: {avg_acc:.4f}")

        results.append({"Gamma": gamma, "KTA": kta, "CV_Accuracy": avg_acc})

    return pd.DataFrame(results)


def main():
    X, y = load_data()

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    df_results = tune_gamma(X_train, y_train)

    best_row = df_results.loc[df_results["CV_Accuracy"].idxmax()]
    print(f"Best Gamma: {best_row['Gamma']} (Acc: {best_row['CV_Accuracy']:.4f})")

    plt.figure(figsize=(10, 6))

    sns.lineplot(
        data=df_results,
        x="Gamma",
        y="CV_Accuracy",
        marker="o",
        label="CV Accuracy",
        color="blue",
    )

    ax2 = plt.gca().twinx()
    sns.lineplot(
        data=df_results,
        x="Gamma",
        y="KTA",
        marker="x",
        label="Kernel Alignment (KTA)",
        color="green",
        ax=ax2,
    )

    plt.title(f"Gamma Optimization for {FEATURE_MAP}")
    ax2.set_ylabel("Kernel-Target Alignment")
    plt.legend(loc="upper left")
    plt.grid(True, alpha=0.3)
    plt.savefig("pima_analysis_results/gamma_tuning.png")
    plt.show()


if __name__ == "__main__":
    main()

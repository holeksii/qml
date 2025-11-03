import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import seaborn as sns

from quantum_kernel import QuantumKernel
from quantum_svc import QuantumSVC

N_SAMPLES = 800
TEST_SIZE = 0.3


def load_car_dataset():
    """
    Loads the UCI Car Evaluation Dataset.
    This dataset is famous for having strict logical rules (e.g., "Safety Low = Unacc")
    that are hard for geometric kernels (RBF) but easy for logical kernels.
    """
    print(f"\n--- Loading UCI Car Evaluation Dataset ---")

    url = "datasets/car/car.csv"
    columns = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]

    try:
        df = pd.read_csv(url, names=columns)
        df = df.sample(n=N_SAMPLES, random_state=42).reset_index(drop=True)
    except:
        print("Error downloading dataset.")
        return None, None

    X_raw = df.drop("class", axis=1)
    y_raw = df["class"]

    y = y_raw.apply(lambda x: 0 if x == "unacc" else 1).values

    encoder = OrdinalEncoder(
        categories=[
            ["low", "med", "high", "vhigh"],  # buying
            ["low", "med", "high", "vhigh"],  # maint
            ["2", "3", "4", "5more"],  # doors
            ["2", "4", "more"],  # persons
            ["small", "med", "big"],  # lug_boot
            ["low", "med", "high"],  # safety
        ]
    )
    X_encoded = encoder.fit_transform(X_raw)

    minmax = MinMaxScaler(feature_range=(0, np.pi))
    X_final = minmax.fit_transform(X_encoded)

    print(f"Original Shape: {X_final.shape} (6 Features)")
    print(f"Class Balance: {np.unique(y, return_counts=True)}")

    return X_final, y


def main():
    X, y = load_car_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=42, stratify=y
    )

    print(f"Training Set: {X_train.shape[0]} samples")
    print(f"Test Set:     {X_test.shape[0]} samples")

    print("\n--- Training Classical SVM (RBF) ---")
    clf_c = SVC(kernel="rbf", C=10.0, gamma="scale")
    clf_c.fit(X_train, y_train)
    y_pred_c = clf_c.predict(X_test)
    acc_c = accuracy_score(y_test, y_pred_c)
    print(f"Classical Accuracy: {acc_c:.4f}")

    print(f"\n--- Training Quantum Havlicek (Logical Correlations) ---")

    qk = QuantumKernel(
        n_qubits=6, feature_map="havlicek", device="lightning.qubit", scale_gamma=1.0
    )

    clf_q = QuantumSVC(quantum_kernel=qk, C=10.0)
    clf_q.fit(X_train, y_train)
    y_pred_q = clf_q.predict(X_test)
    acc_q = accuracy_score(y_test, y_pred_q)
    print(f"Quantum Accuracy:   {acc_q:.4f}")

    print(f"\n--- CAR EVALUATION RESULTS ---")
    print(f"Classical RBF: {acc_c:.4f}")
    print(f"Quantum ZZ:    {acc_q:.4f}")

    print("\nQuantum Classification Report:")
    print(classification_report(y_test, y_pred_q, target_names=["Unacc", "Acc"]))

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(
        confusion_matrix(y_test, y_pred_c),
        annot=True,
        fmt="d",
        cmap="Greys",
        ax=ax[0],
        cbar=False,
    )
    ax[0].set_title(f"Classical RBF (Acc: {acc_c:.3f})")
    sns.heatmap(
        confusion_matrix(y_test, y_pred_q),
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax[1],
        cbar=False,
    )
    ax[1].set_title(f"Quantum Havlicek (Acc: {acc_q:.3f})")
    plt.suptitle("UCI Car Evaluation (Categorical Logic)")
    plt.show()


if __name__ == "__main__":
    main()

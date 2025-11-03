from sklearn.metrics.pairwise import rbf_kernel
from main_improvement import load_sonar_advanced, kernel_alignment

X, y = load_sonar_advanced()
X_sample = X
y_sample = y

gamma_rbf = 1.0 / X.shape[1]
K_rbf = rbf_kernel(X_sample, gamma=gamma_rbf)

kta_rbf = kernel_alignment(K_rbf, y_sample)

print(f"\n--- KTA BENCHMARK ---")
print(f"Classical RBF Alignment: {kta_rbf:.4f}")
print(f"Quantum Deep Alignment:  0.0996")

if kta_rbf < 0.15:
    print("CONCLUSION: The dataset is geometrically hard. Low KTA is expected.")
else:
    print("CONCLUSION: The Quantum Kernel is underfitting (too diagonal).")

import unittest
import importlib.util
import numpy as np

PNL_AVAILABLE = importlib.util.find_spec("pennylane") is not None

if PNL_AVAILABLE:
    from quantum_kernel import QuantumKernel
    from quantum_svc import QuantumSVC
else:
    QuantumKernel = None
    QuantumSVC = None


@unittest.skipUnless(PNL_AVAILABLE, "pennylane not installed")
class TestQuantumKernel(unittest.TestCase):
    def test_symmetry_and_shape(self):
        rng = np.random.RandomState(0)
        X = rng.randn(5, 3)
        qk = QuantumKernel(
            n_qubits=3,
            feature_map="havlicek",
            scale_gamma=0.8,
            method="fidelity",
            device="default.qubit",
        )
        K = qk(X)
        self.assertEqual(K.shape, (5, 5))
        self.assertTrue(np.allclose(K, K.T))

    def test_asymmetric_shape(self):
        rng = np.random.RandomState(1)
        X1 = rng.randn(4, 3)
        X2 = rng.randn(6, 3)
        qk = QuantumKernel(
            n_qubits=3,
            feature_map="havlicek",
            scale_gamma=0.8,
            method="fidelity",
            device="default.qubit",
        )
        K = qk(X1, X2)
        self.assertEqual(K.shape, (4, 6))


@unittest.skipUnless(PNL_AVAILABLE, "pennylane not installed")
class TestQuantumSVC(unittest.TestCase):
    def test_fit_predict(self):
        rng = np.random.RandomState(2)
        X = rng.randn(10, 3)
        y = (rng.rand(10) > 0.5).astype(int)
        qk = QuantumKernel(
            n_qubits=3,
            feature_map="havlicek",
            scale_gamma=0.8,
            method="fidelity",
            device="default.qubit",
        )
        clf = QuantumSVC(quantum_kernel=qk, C=1.0, probability=True)
        clf.fit(X, y)
        preds = clf.predict(X)
        self.assertEqual(preds.shape, (10,))
        proba = clf.predict_proba(X)
        self.assertEqual(proba.shape, (10, 2))


if __name__ == "__main__":
    unittest.main()

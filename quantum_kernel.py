import pennylane as qml
import numpy as np
from typing import Callable, Union, Optional, Literal
from tqdm.auto import tqdm
from functools import lru_cache
import os
import hashlib


class QuantumKernel:

    def __init__(
        self,
        n_qubits: Optional[int] = None,
        device: Union[str, "qml.Device"] = "lightning.qubit",
        feature_map: Union[
            Literal["havlicek", "pima_deep", "pima_best", "pima_opt", "pulsar_hybrid"],
            Callable,
        ] = "havlicek",
        method: Literal["fidelity", "overlap"] = "fidelity",
        scale_gamma: float = 1.0,
        cache_maxsize: Optional[int] = None,
        cache_dir="kernel_cache",
    ) -> None:

        if isinstance(device, str):
            self.dev = qml.device(device, wires=n_qubits)
        else:
            self.dev = device

        self.n_qubits = n_qubits if n_qubits is not None else len(self.dev.wires)
        self.scale_gamma = scale_gamma
        self.feature_map_name = (
            feature_map if isinstance(feature_map, str) else "custom_callable"
        )
        self.feature_map = self._select_feature_map(feature_map)
        self.method = method

        self.qnode = self._create_qnode()
        self._cached_execution = lru_cache(maxsize=cache_maxsize)(
            self._compute_result_on_tuple
        )

        self.cache_dir = cache_dir

    def _select_feature_map(self, map_spec: Union[str, Callable]) -> Callable:
        if callable(map_spec):
            return map_spec
        maps = {
            "havlicek": self._feature_map_havlicek,
            "pima_best": self._feature_map_pima_hybrid_best,
            "pima_opt": self._feature_map_arctan_shallow,
            "pulsar_hybrid": self._feature_map_pulsar_hybrid,
            "pima_deep": self._feature_map_arctan_deep,
        }
        if map_spec not in maps:
            raise ValueError(f"Unknown feature map: {map_spec}")
        return maps[map_spec]

    # --- Feature Maps ---
    def _feature_map_pulsar_hybrid(self, x: np.ndarray) -> None:
        skewed_indices = {2, 3, 4, 5, 7}
        for i in range(self.n_qubits):
            qml.Hadamard(wires=i)
            val = x[i] * self.scale_gamma
            if i in skewed_indices:
                qml.RY(2.0 * np.arctan(val), wires=i)
            else:
                qml.RY(val, wires=i)
        entanglement_pairs = [(2, 3), (7, 6), (2, 0), (6, 5), (5, 4)]
        for control, target in entanglement_pairs:
            if control < self.n_qubits and target < self.n_qubits:
                qml.CNOT(wires=[control, target])

        for i in range(self.n_qubits):
            val = x[i] * self.scale_gamma
            if i in skewed_indices:
                qml.RX(2.0 * np.arctan(val), wires=i)
            else:
                qml.RX(val, wires=i)

    def _feature_map_arctan_shallow(self, x: np.ndarray) -> None:
        for i in range(self.n_qubits):
            qml.Hadamard(wires=i)
            qml.RY(2.0 * np.arctan(x[i] * self.scale_gamma), wires=i)
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        for i in range(self.n_qubits):
            qml.RZ(2.0 * np.arctan(x[i] * self.scale_gamma), wires=i)

    def _feature_map_pima_hybrid_best(self, x: np.ndarray) -> None:
        skewed_indices = {4, 6, 7}
        for i in range(self.n_qubits):
            qml.Hadamard(wires=i)
            if i in skewed_indices:
                qml.RY(2.0 * np.arctan(x[i] * self.scale_gamma), wires=i)
            else:
                qml.RY(x[i] * self.scale_gamma, wires=i)

        if self.n_qubits >= 8:
            qml.CNOT(wires=[7, 0])
            qml.CNOT(wires=[3, 5])
            qml.CNOT(wires=[1, 4])
            qml.CNOT(wires=[2, 7])
            qml.CNOT(wires=[6, 5])
            qml.CNOT(wires=[4, 2])
        else:
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        for i in range(self.n_qubits):
            if i in skewed_indices:
                qml.RX(2.0 * np.arctan(x[i] * self.scale_gamma), wires=i)
            else:
                qml.RX(x[i] * self.scale_gamma, wires=i)

    def _feature_map_havlicek(self, x: np.ndarray) -> None:
        for i in range(self.n_qubits):
            qml.Hadamard(wires=i)
            qml.RZ(x[i] * self.scale_gamma, wires=i)
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
            qml.RZ((np.pi - x[i] * x[i + 1]) * self.scale_gamma, wires=i + 1)
            qml.CNOT(wires=[i, i + 1])

    def _feature_map_arctan_deep(self, x: np.ndarray) -> None:
        for i in range(self.n_qubits):
            qml.Hadamard(wires=i)
            qml.RY(2.0 * np.arctan(x[i] * self.scale_gamma), wires=i)
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        for i in range(self.n_qubits):
            qml.RX(2.0 * np.arctan(x[i] * self.scale_gamma), wires=i)
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])

    def _create_qnode(self):
        if self.method == "fidelity":

            @qml.qnode(self.dev)
            def circuit(x1, x2):
                self.feature_map(x1)
                qml.adjoint(self.feature_map)(x2)
                return qml.probs(wires=range(self.n_qubits))

            return circuit
        elif self.method == "overlap":

            @qml.qnode(self.dev)
            def circuit(x1, x2):
                self.feature_map(x1)
                qml.adjoint(self.feature_map)(x2)
                return qml.state()

            return circuit

    def _compute_result_on_tuple(self, t1: tuple, t2: tuple) -> float:
        x1 = np.array(t1)
        x2 = np.array(t2)
        if self.method == "fidelity":
            return self.qnode(x1, x2)[0]
        else:
            return np.abs(self.qnode(x1, x2)[0]) ** 2

    def evaluate(self, x1: np.ndarray, x2: np.ndarray) -> float:
        return self._cached_execution(tuple(x1), tuple(x2))

    def _generate_cache_filename(self, X1, X2, cache_dir="kernel_cache"):
        os.makedirs(cache_dir, exist_ok=True)

        n1 = len(X1)
        n2 = len(X2) if X2 is not None else len(X1)
        config_str = f"{self.feature_map_name}_{self.scale_gamma}_{self.method}_{self.n_qubits}_{n1}x{n2}"

        data_sample = X1.flat[::10] if X1.size > 1000 else X1.flatten()
        if X2 is not None:
            data_sample_2 = X2.flat[::10] if X2.size > 1000 else X2.flatten()
            data_str = f"{data_sample.tobytes()}_{data_sample_2.tobytes()}"
        else:
            data_str = f"{data_sample.tobytes()}_symmetric"

        config_hash = hashlib.md5(config_str.encode()).hexdigest()[:6]
        data_hash = hashlib.md5(data_str.encode()).hexdigest()[:6]

        filename = (
            f"{cache_dir}/kernel_{self.feature_map_name}_{config_hash}_{data_hash}.npy"
        )
        return filename

    def __call__(
        self, X1: np.ndarray, X2: np.ndarray = None, use_disk_cache: bool = True
    ) -> np.ndarray:
        if X2 is None:
            X2 = X1
            is_symmetric = True
        else:
            is_symmetric = (X1 is X2) or (X1.shape == X2.shape and np.allclose(X1, X2))

        if use_disk_cache:
            cache_X2 = None if is_symmetric else X2
            cache_path = self._generate_cache_filename(
                X1, cache_X2, cache_dir=self.cache_dir
            )
            print(f"Cache path: {cache_path}")

            if os.path.exists(cache_path):
                print(f"  [QuantumKernel] Loading cached matrix from {cache_path}...")
                loaded_matrix = np.load(cache_path)

                expected_shape = (len(X1), len(X2))
                if loaded_matrix.shape != expected_shape:
                    print(
                        f"  [QuantumKernel] Warning: Cache shape mismatch {loaded_matrix.shape} != {expected_shape}. Recomputing."
                    )
                else:
                    return loaded_matrix

        n1, n2 = len(X1), len(X2)
        kernel_matrix = np.zeros((n1, n2))

        pbar = tqdm(
            total=n1 * n2 if not is_symmetric else (n1 * (n1 + 1)) // 2,
            desc=f"Quantum Kernel ({self.feature_map_name})",
        )

        if is_symmetric:
            for i in range(n1):
                for j in range(i, n1):
                    val = self.evaluate(X1[i], X1[j])
                    kernel_matrix[i, j] = val
                    kernel_matrix[j, i] = val
                    pbar.update(1)
        else:
            for i in range(n1):
                for j in range(n2):
                    kernel_matrix[i, j] = self.evaluate(X1[i], X2[j])
                    pbar.update(1)
        pbar.close()

        if use_disk_cache:
            print(f"  [QuantumKernel] Saving matrix to {cache_path}...")
            np.save(cache_path, kernel_matrix)

        return kernel_matrix

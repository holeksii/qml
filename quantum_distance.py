import pennylane as qml
from typing import Union, Callable, Optional
from functools import lru_cache
import numpy as np


class QuantumDistance:
    """
    QuantumDistance provides distance computations between quantum states
    using fidelity, Bures, or Hilbert–Schmidt distances.
    Compatible with sklearn metrics.
    """

    def __init__(
        self,
        n_qubits: Optional[int] = None,
        device: Union[str, "qml.Device"] = "lightning.qubit",
        feature_map: Union[str, Callable] = "zz",
        method: str = "fidelity",
        scale_gamma: float = 1.0,
        cache_maxsize: Optional[int] = 10000,
    ):
        if isinstance(device, str):
            self.dev = qml.device(device, wires=n_qubits)
        else:
            self.dev = device

        self.n_qubits = n_qubits if n_qubits is not None else len(self.dev.wires)
        self.scale_gamma = scale_gamma
        self.feature_map = self._select_feature_map(feature_map)
        self.distance_func = self._select_distance_method(method, cache_maxsize)

    def _select_feature_map(self, map_spec: Union[str, Callable]) -> Callable:
        if callable(map_spec):
            return map_spec
        maps = {
            "havlicek": self._feature_map_havlicek,
            "zz": self._feature_map_havlicek,
            "pulsar_hybrid": self._feature_map_pulsar_hybrid,
        }
        if map_spec not in maps:
            raise ValueError(f"Unknown feature map: {map_spec}")
        return maps[map_spec]

    def _feature_map_pulsar_hybrid(self, x: np.ndarray) -> None:
        """
        Specific hybrid feature map optimized for Pulsar data.
        Uses arctan encoding for skewed features and targeted entanglement.
        """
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

    def _feature_map_havlicek(self, x: np.ndarray) -> None:
        """Standard ZZ Feature Map proposed by Havlicek et al."""
        for i in range(self.n_qubits):
            qml.Hadamard(wires=i)
            qml.RZ(x[i] * self.scale_gamma, wires=i)
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
            qml.RZ((np.pi - x[i] * x[i + 1]) * self.scale_gamma, wires=i + 1)
            qml.CNOT(wires=[i, i + 1])

    def _select_distance_method(
        self, method: Union[str, Callable], cache_maxsize: int
    ) -> Callable:
        if callable(method):
            return method
        methods = {
            "fidelity": self._fidelity_distance,
            "bures": self._bures_distance,
            "hilbert-schmidt": self._hilbert_schmidt_distance,
        }
        if method not in methods:
            raise ValueError(f"Unknown distance method: {method}")
        return methods[method](cache_maxsize)

    def _state_circuit(self, x: np.ndarray) -> np.ndarray:
        @qml.qnode(self.dev)
        def circuit():
            self.feature_map(x)
            return qml.state()

        return circuit()

    def _fidelity_distance(self, cache_maxsize):
        @lru_cache(maxsize=cache_maxsize)
        def cached_state(x_tuple):
            return self._state_circuit(np.array(x_tuple))

        def distance(x1: np.ndarray, x2: np.ndarray) -> float:
            state1 = cached_state(tuple(x1))
            state2 = cached_state(tuple(x2))
            fidelity = np.abs(np.vdot(state1, state2)) ** 2
            return 1 - fidelity

        return distance

    def _bures_distance(self, cache_maxsize):
        @lru_cache(maxsize=cache_maxsize)
        def cached_state(x_tuple):
            return self._state_circuit(np.array(x_tuple))

        def distance(x1: np.ndarray, x2: np.ndarray) -> float:
            state1 = cached_state(tuple(x1))
            state2 = cached_state(tuple(x2))
            fidelity = np.abs(np.vdot(state1, state2)) ** 2
            fidelity = np.clip(fidelity, 0.0, 1.0)
            return np.sqrt(2 * (1 - np.sqrt(fidelity)))

        return distance

    def _hilbert_schmidt_distance(self, cache_maxsize):
        @lru_cache(maxsize=cache_maxsize)
        def cached_state(x_tuple):
            return self._state_circuit(np.array(x_tuple))

        def distance(x1: np.ndarray, x2: np.ndarray) -> float:
            state1 = cached_state(tuple(x1))
            state2 = cached_state(tuple(x2))
            diff = state1 - state2
            return np.linalg.norm(diff) ** 2

        return distance

    def __call__(self, X1: np.ndarray, X2: np.ndarray) -> float:
        return self.distance_func(X1, X2)

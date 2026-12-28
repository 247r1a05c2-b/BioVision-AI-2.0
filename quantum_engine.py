from __future__ import annotations
import pennylane as qml
from pennylane import numpy as np

class QuantumClassifier:
    """Small variational quantum classifier for binary educational experiments."""
    def __init__(self, n_qubits=4, steps=15, layers=2, learning_rate=0.04):
        self.n_qubits = int(n_qubits)
        self.steps = int(steps)
        self.layers = int(layers)
        self.learning_rate = float(learning_rate)
        self.dev = qml.device("default.qubit", wires=self.n_qubits)
        self.weights = None

        @qml.qnode(self.dev, interface="autograd")
        def circuit(features, weights):
            qml.AngleEmbedding(features, wires=range(self.n_qubits), rotation="Y")
            qml.BasicEntanglerLayers(weights, wires=range(self.n_qubits))
            return qml.expval(qml.PauliZ(0))
        self.circuit = circuit

    def _probability(self, x, weights):
        expectation = self.circuit(x, weights)
        return (1.0 - expectation) / 2.0

    def fit(self, X, y):
        Xq = np.asarray(X, requires_grad=False)
        yq = np.asarray(1.0 - 2.0 * np.asarray(y), requires_grad=False)
        rng = np.random.default_rng(17)
        self.weights = np.array(0.01 * rng.standard_normal((self.layers, self.n_qubits)), requires_grad=True)
        opt = qml.AdamOptimizer(stepsize=self.learning_rate)
        def loss(weights):
            predictions = np.stack([self.circuit(x, weights) for x in Xq])
            return np.mean((predictions - yq) ** 2)
        for _ in range(self.steps):
            self.weights = opt.step(loss, self.weights)
        return self

    def predict_proba(self, X):
        Xq = np.asarray(X, requires_grad=False)
        scores = [float(self._probability(x, self.weights)) for x in Xq]
        return np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)

from __future__ import annotations
import numpy as onp
import pennylane as qml
from pennylane import numpy as np

class QuantumClassifier:
    """Small variational quantum classifier with bounded mini-batch training.

    The simulator is classical software. A fixed, stratified training subset keeps
    interactive cloud demos responsive; classical baselines still use the full split.
    """
    def __init__(self, n_qubits=4, steps=4, layers=2, learning_rate=0.04, max_train_samples=64):
        self.n_qubits = int(n_qubits)
        self.steps = max(1, min(int(steps), 8))
        self.layers = int(layers)
        self.learning_rate = float(learning_rate)
        self.max_train_samples = int(max_train_samples)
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
        X_all = onp.asarray(X, dtype=float)
        y_all = onp.asarray(y, dtype=int)
        if X_all.ndim != 2 or X_all.shape[1] != self.n_qubits:
            raise ValueError(f"Expected a 2D feature matrix with {self.n_qubits} columns.")
        if len(X_all) != len(y_all) or len(y_all) < 4:
            raise ValueError("Quantum training requires at least four aligned records.")

        # Deterministic, balanced subset: limits simulator work on free cloud instances.
        rng = onp.random.default_rng(17)
        chosen = []
        classes = onp.unique(y_all)
        per_class = max(2, self.max_train_samples // max(1, len(classes)))
        for label in classes:
            indices = onp.flatnonzero(y_all == label)
            take = min(len(indices), per_class)
            chosen.extend(rng.choice(indices, size=take, replace=False).tolist())
        chosen = onp.asarray(chosen[:self.max_train_samples], dtype=int)
        Xq = np.asarray(X_all[chosen], requires_grad=False)
        yq = np.asarray(1.0 - 2.0 * y_all[chosen], requires_grad=False)

        self.weights = np.array(0.01 * rng.standard_normal((self.layers, self.n_qubits)), requires_grad=True)
        opt = qml.AdamOptimizer(stepsize=self.learning_rate)

        def loss(weights):
            predictions = np.stack([self.circuit(x, weights) for x in Xq])
            return np.mean((predictions - yq) ** 2)

        for _ in range(self.steps):
            self.weights = opt.step(loss, self.weights)
        return self

    def predict_proba(self, X):
        if self.weights is None:
            raise RuntimeError("QuantumClassifier must be fitted before prediction.")
        Xq = onp.asarray(X, dtype=float)
        scores = [float(self._probability(x, self.weights)) for x in Xq]
        return onp.clip(onp.asarray(scores, dtype=float), 0.0, 1.0)

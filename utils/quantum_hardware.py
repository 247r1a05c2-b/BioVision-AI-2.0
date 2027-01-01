from __future__ import annotations
"""Optional IBM Quantum hardware execution. Token is supplied per run and never stored."""
import numpy as np

def run_ibm_hardware_circuit(token: str, features, backend_name: str = "", shots: int = 1024):
    token = str(token or "").strip()
    if not token:
        raise ValueError("Enter an IBM Quantum API token for this run.")
    try:
        from qiskit import QuantumCircuit
        from qiskit_ibm_runtime import QiskitRuntimeService, Sampler
    except ImportError as exc:
        raise RuntimeError("Hardware dependencies are not installed. Install requirements-quantum-hardware.txt and redeploy.") from exc
    values = np.asarray(features, dtype=float).reshape(-1)
    if len(values) < 4:
        values = np.pad(values, (0, 4-len(values)))
    values = np.clip(values[:4], -3.14159, 3.14159)
    service = QiskitRuntimeService(channel="ibm_quantum", token=token)
    if backend_name.strip():
        backend = service.backend(backend_name.strip())
        if getattr(backend, "num_qubits", 0) < 4:
            raise ValueError("Selected backend must have at least four qubits.")
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=4)
    circuit = QuantumCircuit(4)
    for wire, value in enumerate(values):
        circuit.ry(float(value), wire)
    circuit.cx(0, 1); circuit.cx(1, 2); circuit.cx(2, 3)
    circuit.rz(float(np.mean(values)), 0)
    circuit.measure_all()
    sampler = Sampler(backend)
    job = sampler.run([circuit], shots=max(128, min(int(shots), 4096)))
    result = job.result()
    counts = result[0].data.meas.get_counts()
    return {
        "backend": backend.name,
        "job_id": str(job.job_id()),
        "shots": max(128, min(int(shots), 4096)),
        "counts": {str(k): int(v) for k,v in counts.items()},
        "circuit": "4-qubit angle encoding + linear entanglement + measurement",
        "note": "This is a hardware execution smoke test of encoded image features, not a clinically validated or hardware-trained disease classifier."
    }

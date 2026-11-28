import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import average_gate_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import depolarizing_error
from qiskit_ibm_runtime.fake_provider import FakeKingston
from hardware import split_bitstrings, transpiled_circuit
from noise_sweep import depolarizing_param, sample_noisy, scaled_noise_model


@pytest.fixture(scope="module")
def backend():
    return FakeKingston()


@pytest.fixture(scope="module")
def lih(backend):
    # Transpiling takes a few seconds, so the tests share one circuit
    return transpiled_circuit("lih", 2, backend)


def usable_share(bitstrings, norb, nelec):
    alpha, beta = split_bitstrings(bitstrings, norb)
    right = [
        bin(a).count("1") == nelec[0] and bin(b).count("1") == nelec[1]
        for a, b in zip(alpha, beta)
    ]
    return np.mean(right)


def test_depolarizing_param():

    # The channel's average gate infidelity should come back as the error we put in
    for n_qubits in [1, 2]:
        for error in [1e-4, 2e-3, 0.05]:
            lam = depolarizing_param(error, n_qubits)
            channel = depolarizing_error(lam, n_qubits).to_quantumchannel()
            assert np.isclose(1 - average_gate_fidelity(channel), error)


def test_noise_model_covers_gates(backend):

    noise = scaled_noise_model(backend, 1)
    assert {"sx", "x", "cz", "measure"} <= set(noise.noise_instructions)


def test_zero_noise_keeps_every_shot(backend, lih):

    isa, norb, nelec, _ = lih
    assert usable_share(sample_noisy(isa, backend, 0, 300, seed=0), norb, nelec) == 1


def test_readout_error_scales(backend):

    # A qubit left in |0> can only read 1 through readout error. We pick a qubit
    # with a typical error, since a few on the chip are broken
    errors = {q[0]: props.error for q, props in backend.target["measure"].items()}
    qubit = min(errors, key=lambda q: abs(errors[q] - np.median(list(errors.values()))))
    circuit = QuantumCircuit(backend.num_qubits, 1)
    circuit.measure(qubit, 0)
    n_shots = 20000
    for scale in [1, 2]:
        noise = scaled_noise_model(backend, scale)
        simulator = AerSimulator(noise_model=noise, seed_simulator=0)
        counts = simulator.run(circuit, shots=n_shots).result().get_counts()
        p = scale * errors[qubit]
        assert abs(counts.get("1", 0) / n_shots - p) < 5 * np.sqrt(p / n_shots)


def test_more_noise_fewer_usable_shots(backend, lih):

    isa, norb, nelec, _ = lih
    low = usable_share(sample_noisy(isa, backend, 1, 400, seed=0), norb, nelec)
    high = usable_share(sample_noisy(isa, backend, 3, 400, seed=0), norb, nelec)
    assert 0 < high < low < 1

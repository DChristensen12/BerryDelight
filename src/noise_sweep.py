import os
import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from qiskit_ibm_runtime import SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeKingston
from circuits import configs_from_bitstrings
from hardware import split_bitstrings, transpiled_circuit
from utils import (
    epstein_nesbet_order,
    errors_by_size,
    reference_config,
    subspace_energy,
)


def depolarizing_param(error: float, n_qubits: int) -> float:
    """Depolarizing parameter whose average gate infidelity equals error"""

    # A depolarizing channel with parameter lam has infidelity lam (d - 1) / d
    d = 2**n_qubits
    return min(error * d / (d - 1), 1.0)


def scaled_noise_model(backend, scale: float) -> NoiseModel:
    """Depolarizing gate errors and readout errors from the backend, times scale"""

    noise = NoiseModel()
    for name in ["sx", "x", "cz"]:
        for qubits, props in backend.target[name].items():
            if props is None or props.error == 0:
                continue
            n = len(qubits)
            p = depolarizing_param(scale * props.error, n)
            noise.add_quantum_error(depolarizing_error(p, n), name, qubits)
    for qubits, props in backend.target["measure"].items():
        p = min(scale * props.error, 0.5)
        noise.add_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]), qubits)
    return noise


def sample_noisy(isa, backend, scale: float, n_shots: int, seed: int):
    """Bitstrings from the transpiled circuit on a simulator with scaled noise"""

    simulator = AerSimulator(noise_model=scaled_noise_model(backend, scale))
    sampler = SamplerV2(mode=simulator)
    sampler.options.simulator.seed_simulator = seed
    return sampler.run([isa], shots=n_shots).result()[0].data.meas.get_bitstrings()


def main(
    results_dir: str,
    molecules: list[str],
    scales: list[float],
    n_shots: int,
    n_repeats: int,
    n_reps: int,
    seed: int,
    overwrite: bool,
):

    backend = FakeKingston()
    for molecule in molecules:
        in_path = f"{results_dir}/hamiltonians/{molecule}.npz"
        out_path = f"{results_dir}/noise_sweep/{molecule}.npz"
        if not os.path.exists(in_path):
            print(
                f"Skipping {molecule}, no hamiltonian at {in_path}, run make molecules"
            )
            continue
        if os.path.exists(out_path) and not overwrite:
            print(f"Skipping {out_path}, already done")
            continue

        data = np.load(in_path)
        H, E, labels = data["H"], data["E"], data["labels"]
        sizes = np.unique(np.geomspace(1, len(H), 40).astype(int))
        err_en = errors_by_size(
            H, epstein_nesbet_order(H, [reference_config(H)], len(H)), E[0], sizes
        )

        isa, norb, nelec, _ = transpiled_circuit(molecule, n_reps, backend)
        print(
            f"{molecule}: {2 * norb} qubits, {isa.num_nonlocal_gates()} two-qubit gates"
        )

        # Whether a rare but important configuration appears depends on the seed, so
        # every noise level gets several runs with different seeds
        usable, n_found, e_found, errors = [], [], [], []
        for scale in scales:
            for repeat in range(n_repeats):
                bitstrings = sample_noisy(isa, backend, scale, n_shots, seed + repeat)
                alpha, beta = split_bitstrings(bitstrings, norb)
                found, counts = configs_from_bitstrings(alpha, beta, labels)
                usable.append(counts.sum() / n_shots)
                n_found.append(len(found))
                e_found.append(subspace_energy(H, found) - E[0])
                errors.append(errors_by_size(H, found, E[0], sizes))
            share, n, e = (
                np.median(x[-n_repeats:]) for x in (usable, n_found, e_found)
            )
            print(
                f"noise x{scale:<4}: {share:.0%} of shots usable, "
                f"{n:.0f} configurations, error {1000 * e:.2f} mHa"
            )

        shape = (len(scales), n_repeats)
        err = np.reshape(errors, (*shape, -1))  # scales x repeats x sizes
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.savez(
            out_path,
            scales=np.array(scales),
            usable=np.reshape(usable, shape),
            n_found=np.reshape(n_found, shape),
            e_found=np.reshape(e_found, shape),
            err=err,
            err_en=err_en,
            sizes=sizes,
            n_shots=n_shots,
            n_repeats=n_repeats,
        )


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("-m", "--molecules", nargs="+", default=["lih", "h2o", "h6"])
    parser.add_argument(
        "-s", "--scales", type=float, nargs="+", default=[0, 0.5, 1, 2, 4]
    )
    parser.add_argument("-n", "--n-shots", type=int, default=2000)
    parser.add_argument("-r", "--n-repeats", type=int, default=3)
    parser.add_argument("--n-reps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    _args = parser.parse_args()
    main(**vars(_args))

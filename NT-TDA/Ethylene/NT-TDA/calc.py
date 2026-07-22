import csv
import os
import re
import time

import numpy as np
from nest import nttda
from pyscf import dft, gto


# Calculation settings
XC_FUNCTIONALS = [
    "blyp",
    "b3lyp",
    "bhandhlyp",
    "pbe0",
    "cam-b3lyp",
    "tpss"
]

DELTA_S_VALUES = [
    -1,
    0
]

BASIS_SET = "aug-cc-pvtz"
NUM_EXCITED_STATES = 10
MAX_MEMORY_MB = 40000
RESULT_ROOT = "results"
HARTREE_TO_EV = 27.211386245988


# Validate calculation settings
invalid_delta_s = [
    delta_s
    for delta_s in DELTA_S_VALUES
    if delta_s not in (-1, 0, 1)
]

if invalid_delta_s:
    raise ValueError(
        f"Invalid deltaS values: {invalid_delta_s}. "
        "Allowed values are -1, 0, and 1."
    )

if not XC_FUNCTIONALS:
    raise ValueError("XC_FUNCTIONALS cannot be empty.")

if not DELTA_S_VALUES:
    raise ValueError("DELTA_S_VALUES cannot be empty.")


# Get the Slurm array task ID
task_id = os.environ.get("SLURM_ARRAY_TASK_ID", "0")

if "SLURM_ARRAY_TASK_ID" not in os.environ:
    print("Warning: SLURM_ARRAY_TASK_ID not found; using task ID 0.")

geometry_path = f"xyz/{task_id}.xyz"

if not os.path.exists(geometry_path):
    raise FileNotFoundError(f"Input file not found: {geometry_path}")


# Create a safe directory name
def make_directory_name(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())


# Run the triplet ROKS calculation
def run_triplet_roks(molecule, xc_functional):
    roks_solver = dft.ROKS(molecule)
    roks_solver.xc = xc_functional

    print(
        f"Task {task_id}: Running triplet ROKS "
        f"with {xc_functional}..."
    )
    roks_solver.kernel()

    if not roks_solver.converged:
        print(
            f"Task {task_id}: Standard ROKS with "
            f"{xc_functional} did not converge; using Newton solver."
        )

        newton_solver = roks_solver.newton()
        newton_solver.kernel()
        roks_solver = newton_solver.undo_newton()

    return roks_solver


# Run one NTTDA calculation
def run_nttda(roks_solver, delta_s):
    solver = nttda.NTTDA(roks_solver)
    solver.nstates = NUM_EXCITED_STATES
    solver.deltaS = delta_s
    solver.verbose = 0

    start_time = time.perf_counter()
    solver.kernel()
    elapsed_time = time.perf_counter() - start_time

    return solver, elapsed_time


# Save one NTTDA result
def save_nttda_results(
    output_path,
    reference_energy_ha,
    excitation_energies_ha,
    elapsed_time,
):
    excitation_energies_ha = np.asarray(excitation_energies_ha)
    excitation_energies_ev = excitation_energies_ha * HARTREE_TO_EV
    total_energies_ha = reference_energy_ha + excitation_energies_ha

    with open(output_path, mode="w", newline="") as csv_file:
        writer = csv.writer(csv_file)

        writer.writerow(
            [
                "State",
                "Total_Energy(Ha)",
                "Excitation_Energy(eV)",
                "NTTDA_Time(s)",
            ]
        )

        for state_index, (total_energy, excitation_energy) in enumerate(
            zip(total_energies_ha, excitation_energies_ev),
            start=1,
        ):
            writer.writerow(
                [
                    state_index,
                    total_energy,
                    excitation_energy,
                    elapsed_time,
                ]
            )


print(f"\n=== Task {task_id}: start ===")
print(f"Input file: {geometry_path}")
print(f"Functionals: {XC_FUNCTIONALS}")
print(f"deltaS values: {DELTA_S_VALUES}")


# Build the triplet molecular system
molecule = gto.M(
    atom=geometry_path,
    basis=BASIS_SET,
    spin=2,
    charge=0,
    unit="A",
    symmetry=True,
    verbose=0,
    max_memory=MAX_MEMORY_MB,
)


completed_calculations = 0
failed_calculations = 0


# Loop over functionals in the specified order
for functional_index, xc_functional in enumerate(
    XC_FUNCTIONALS,
    start=1,
):
    functional_name = make_directory_name(xc_functional)
    functional_directory = os.path.join(
        RESULT_ROOT,
        functional_name,
    )

    os.makedirs(functional_directory, exist_ok=True)

    print(
        f"\n--- Functional {functional_index}/"
        f"{len(XC_FUNCTIONALS)}: {xc_functional} ---"
    )

    roks_solver = run_triplet_roks(
        molecule=molecule,
        xc_functional=xc_functional,
    )

    if not roks_solver.converged:
        print(
            f"Task {task_id}: ROKS with {xc_functional} "
            "failed to converge; skipping this functional."
        )
        failed_calculations += len(DELTA_S_VALUES)
        continue

    print(
        f"Task {task_id}: ROKS with {xc_functional} converged."
    )

    # Reuse the ROKS reference for each deltaS
    for delta_s in DELTA_S_VALUES:
        delta_s_directory = os.path.join(
            functional_directory,
            f"deltaS_{delta_s}",
        )
        os.makedirs(delta_s_directory, exist_ok=True)

        output_path = os.path.join(
            delta_s_directory,
            f"result_{task_id}.csv",
        )

        print(
            f"Task {task_id}: Running NTTDA with "
            f"{xc_functional}, deltaS={delta_s}..."
        )

        try:
            nttda_solver, elapsed_time = run_nttda(
                roks_solver=roks_solver,
                delta_s=delta_s,
            )

            print(
                f"Task {task_id}: NTTDA with "
                f"{xc_functional}, deltaS={delta_s} "
                f"finished in {elapsed_time:.6f} s."
            )

            nttda_solver.analyze(verbose=4)

            save_nttda_results(
                output_path=output_path,
                reference_energy_ha=roks_solver.e_tot,
                excitation_energies_ha=nttda_solver.e,
                elapsed_time=elapsed_time,
            )

            completed_calculations += 1
            print(f"Results saved to {output_path}")

        except Exception as error:
            failed_calculations += 1
            print(
                f"Task {task_id}: NTTDA failed for "
                f"{xc_functional}, deltaS={delta_s}: {error}"
            )


print(f"\n=== Task {task_id}: completed ===")
print(f"Successful calculations: {completed_calculations}")
print(f"Failed calculations: {failed_calculations}")

if completed_calculations == 0:
    raise SystemExit(1)
import csv
import os
import time

import numpy as np
from nest import sftda
from pyscf import dft, gto


# Calculation settings
XC_FUNCTIONALS = [
    "blyp",
    "b3lyp",
    "bhandhlyp",
    "pbe0",
    "cam-b3lyp",
    "tpss",
]

BASIS_SET = "aug-cc-pvtz"
NUM_EXCITED_STATES = 10
COLLINEAR_SAMPLES = 50
HARTREE_TO_EV = 27.211386245988
RESULT_ROOT = "results"


# Validate calculation settings
if not XC_FUNCTIONALS:
    raise ValueError("XC_FUNCTIONALS cannot be empty.")


# Get the Slurm array task ID
task_id = os.environ.get("SLURM_ARRAY_TASK_ID", "0")

if "SLURM_ARRAY_TASK_ID" not in os.environ:
    print("Warning: SLURM_ARRAY_TASK_ID not found; using task ID 0.")

geometry_path = f"xyz/{task_id}.xyz"

if not os.path.exists(geometry_path):
    raise FileNotFoundError(f"Input file not found: {geometry_path}")


print(f"\n=== Task {task_id}: start ===")
print(f"Input file: {geometry_path}")
print(f"Functionals: {XC_FUNCTIONALS}")


# Build the molecular system
molecule = gto.M(
    atom=geometry_path,
    basis=BASIS_SET,
    spin=2,
    charge=0,
    unit="A",
    symmetry=True,
    verbose=0,
    max_memory=40000,
)


completed_calculations = 0
failed_calculations = 0


# Loop over functionals in the specified order
for functional_index, xc_functional in enumerate(
    XC_FUNCTIONALS,
    start=1,
):
    functional_directory = os.path.join(
        RESULT_ROOT,
        xc_functional,
    )
    os.makedirs(functional_directory, exist_ok=True)

    output_path = os.path.join(
        functional_directory,
        f"result_{task_id}.csv",
    )

    print(
        f"\n--- Functional {functional_index}/"
        f"{len(XC_FUNCTIONALS)}: {xc_functional} ---"
    )
    print(f"Output file: {output_path}")

    # Run the UKS ground-state calculation
    uks_solver = dft.UKS(molecule)
    uks_solver.xc = xc_functional

    print(
        f"Task {task_id}: Running standard UKS calculation "
        f"with {xc_functional}..."
    )
    uks_solver.kernel()

    if not uks_solver.converged:
        print(
            f"Task {task_id}: Standard UKS with "
            f"{xc_functional} did not converge; using Newton solver."
        )
        uks_solver = uks_solver.newton()
        uks_solver.kernel()

    if not uks_solver.converged:
        print(
            f"Task {task_id}: UKS with {xc_functional} "
            "failed to converge; skipping this functional."
        )
        failed_calculations += 1
        continue

    print(
        f"Task {task_id}: UKS with {xc_functional} converged; "
        "starting SF-TDA."
    )

    try:
        # Run the SF-TDA excited-state calculation
        sf_tda_solver = sftda.TDA_SF(uks_solver)
        sf_tda_solver.nstates = NUM_EXCITED_STATES
        sf_tda_solver.extype = 1
        sf_tda_solver.collinear_samples = COLLINEAR_SAMPLES
        sf_tda_solver.verbose = 0

        start_time = time.perf_counter()
        sf_tda_solver.kernel()
        elapsed_time = time.perf_counter() - start_time

        print(
            f"Task {task_id}: SF-TDA with "
            f"{xc_functional} time = {elapsed_time:.6f} s"
        )

        sf_tda_solver.analyze(verbose=4)

        # Convert and save the calculated energies
        excitation_energies_ha = np.asarray(sf_tda_solver.e)
        excitation_energies_ev = (
            excitation_energies_ha * HARTREE_TO_EV
        )
        state_total_energies_ha = (
            uks_solver.e_tot + excitation_energies_ha
        )

        with open(output_path, mode="w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(
                [
                    "State",
                    "Total_Energy(Ha)",
                    "Excitation_Energy(eV)",
                    "TDDFT_Time(s)",
                ]
            )

            for state_index, (
                total_energy,
                excitation_energy,
            ) in enumerate(
                zip(
                    state_total_energies_ha,
                    excitation_energies_ev,
                ),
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

        completed_calculations += 1
        print(f"Results saved to {output_path}")

    except Exception as error:
        failed_calculations += 1
        print(
            f"Task {task_id}: SF-TDA failed for "
            f"{xc_functional}: {error}"
        )


print(f"\n=== Task {task_id}: completed ===")
print(f"Successful calculations: {completed_calculations}")
print(f"Failed calculations: {failed_calculations}")

if completed_calculations == 0:
    raise SystemExit(1)
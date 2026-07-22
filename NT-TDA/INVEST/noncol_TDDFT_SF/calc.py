import csv
import os
import time

import numpy as np
from nest import sftda
from pyscf import dft, gto


# Calculation settings
XC_FUNCTIONAL = "b3lyp"
BASIS_SET = "aug-cc-pvtz"
NUM_EXCITED_STATES = 10
COLLINEAR_SAMPLES = 50
HARTREE_TO_EV = 27.211386245988


# Get the Slurm array task ID
task_id = os.environ.get("SLURM_ARRAY_TASK_ID", "0")

if "SLURM_ARRAY_TASK_ID" not in os.environ:
    print("Warning: SLURM_ARRAY_TASK_ID not found; using task ID 0.")

geometry_path = f"xyz/{task_id}.xyz"
output_path = f"result_{task_id}.csv"

if not os.path.exists(geometry_path):
    raise FileNotFoundError(f"Input file not found: {geometry_path}")

print(f"\n=== Task {task_id}: start ===")
print(f"Input file: {geometry_path}")
print(f"Output file: {output_path}")


# Build the molecular system
molecule = gto.M(
    atom=geometry_path,
    basis=BASIS_SET,
    spin=2,
    charge=0,
    unit="bohr",
    symmetry=False,
    verbose=0,
    max_memory=40000,
)


# Run the UKS ground-state calculation
uks_solver = dft.UKS(molecule)
uks_solver.xc = XC_FUNCTIONAL

print(f"Task {task_id}: Running standard UKS calculation...")
uks_solver.kernel()

if not uks_solver.converged:
    print(f"Task {task_id}: Standard UKS did not converge; using Newton solver.")
    uks_solver = uks_solver.newton()
    uks_solver.kernel()

if not uks_solver.converged:
    print(f"Task {task_id}: UKS failed to converge; skipping task.")
    raise SystemExit(1)

print(f"Task {task_id}: UKS converged; starting SA-SF-TDA.")


# Run the SA-SF-TDA excited-state calculation
sf_tda_solver = sftda.TDDFT_SF(uks_solver)
sf_tda_solver.nstates = NUM_EXCITED_STATES
sf_tda_solver.extype = 1
sf_tda_solver.collinear_samples = COLLINEAR_SAMPLES
sf_tda_solver.verbose = 0

start_time = time.perf_counter()
sf_tda_solver.kernel()
elapsed_time = time.perf_counter() - start_time

print(f"Task {task_id}: SA-SF-TDA time = {elapsed_time:.6f} s")

sf_tda_solver.analyze(verbose=4)


# Convert and save the calculated energies
excitation_energies_ha = np.asarray(sf_tda_solver.e)
excitation_energies_ev = excitation_energies_ha * HARTREE_TO_EV
state_total_energies_ha = uks_solver.e_tot + excitation_energies_ha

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

    for state_index, (total_energy, excitation_energy) in enumerate(
        zip(state_total_energies_ha, excitation_energies_ev),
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

print(f"=== Task {task_id}: completed successfully ===")
print(f"Results saved to {output_path}")
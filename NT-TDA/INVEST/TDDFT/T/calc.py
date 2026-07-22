import os
import csv
import time
import numpy as np

from pyscf import dft, gto



XC = "b3lyp"
NSTATES = 10
HARTREE_TO_EV = 27.211386245988


task_id = os.environ.get("SLURM_ARRAY_TASK_ID", "0")

if "SLURM_ARRAY_TASK_ID" not in os.environ:
    print("Warning: SLURM_ARRAY_TASK_ID not found, defaulting to 0 for testing.")

xyz_filepath = f"xyz/{task_id}.xyz"
csv_filepath = f"result_{task_id}.csv"

if not os.path.exists(xyz_filepath):
    raise FileNotFoundError(f"Input file not found: {xyz_filepath}")


print(f"\n=== Task {task_id}: start ===")
print(f"Input file: {xyz_filepath}")
print(f"Output file: {csv_filepath}")


mol = gto.M(
    atom=xyz_filepath,
    basis="aug-cc-pvtz",
    spin=0,
    charge=0,
    unit="bohr",
    symmetry=False,
    verbose=0,
    max_memory=40000,
)


mf_rks = dft.RKS(mol)
mf_rks.xc = XC

print(f"Task {task_id}: Running RKS...")
mf_rks.kernel()

if not mf_rks.converged:
    print(
        f"Task {task_id}: Standard RKS did not converge. "
        "Switching to Newton solver..."
    )

    mf_rks = mf_rks.newton()
    mf_rks.kernel()

if not mf_rks.converged:
    print(
        f"Task {task_id}: RKS did not converge even with Newton solver. "
        "Skipping."
    )
    raise SystemExit(1)


print(
    f"Task {task_id}: RKS converged. "
    "Proceeding to triplet TDDFT..."
)


td = mf_rks.TDDFT()
td.nstates = NSTATES
td.singlet = False
td.verbose = 0

td_start = time.perf_counter()
td.kernel()
td_time_s = time.perf_counter() - td_start

print(f"Task {task_id}: TDDFT time = {td_time_s:.6f} s")


if not np.all(np.asarray(td.converged)):
    print(f"Task {task_id}: Some TDDFT states did not converge. Skipping.")
    raise SystemExit(1)


excitation_energies_ha = np.asarray(td.e)
excitation_energies_ev = excitation_energies_ha * HARTREE_TO_EV
total_energies_ha = mf_rks.e_tot + excitation_energies_ha


with open(csv_filepath, mode="w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow(
        [
            "State",
            "Total_Energy(Ha)",
            "Excitation_Energy(eV)",
            "TDDFT_Time(s)",
        ]
    )

    for i, (total_energy, excitation_energy) in enumerate(
        zip(total_energies_ha, excitation_energies_ev),
        start=1,
    ):
        writer.writerow(
            [
                f"T{i}",
                total_energy,
                excitation_energy,
                td_time_s,
            ]
        )


print(f"=== Task {task_id} completed successfully. ===")
print(f"Results saved to {csv_filepath}")
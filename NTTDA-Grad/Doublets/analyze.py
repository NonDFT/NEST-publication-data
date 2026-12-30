"""Reproduce main-text Table 3 (doublet geometries, Te, and MAEs vs ic-MRCISD+Q)."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HARTREE2EV = 27.211386245988

# Literature benchmarks from Wang et al., J. Chem. Phys. 2020, 153, 164109 (Tables I-VI).
BENCHMARKS = [
    ("N2+", "r_NN (A)", "1^2Sigma_g+", "length", 1.124, 1.105, 1.104),
    ("N2+", "r_NN (A)", "2^2Sigma_u+", "length", 1.266, 1.205, 1.262),
    ("N2+", "Te (eV)", "2^2Sigma_u+", "energy", 7.94, 5.45, 6.64),
    ("CH2O+", "r_CO (A)", "1^2B1", "length", 1.203, 1.188, 1.188),
    ("CH2O+", "r_CO (A)", "1^2B2", "length", 1.352, 1.338, 1.338),
    ("CH2O+", "r_CO (A)", "1^2A1", "length", 1.299, 1.275, 1.276),
    ("CH2O+", "r_CO (A)", "2^2B2", "length", 1.231, 1.204, 1.198),
    ("CH2O+", "r_CH (A)", "1^2B1", "length", 1.113, 1.119, 1.118),
    ("CH2O+", "r_CH (A)", "1^2B2", "length", 1.095, 1.099, 1.099),
    ("CH2O+", "r_CH (A)", "1^2A1", "length", 1.103, 1.110, 1.110),
    ("CH2O+", "r_CH (A)", "2^2B2", "length", 1.155, 1.162, 1.171),
    ("CH2O+", "theta_HCH (deg)", "1^2B1", "angle", 121.2, 119.5, 119.8),
    ("CH2O+", "theta_HCH (deg)", "1^2B2", "angle", 123.5, 122.7, 122.8),
    ("CH2O+", "theta_HCH (deg)", "1^2A1", "angle", 135.4, 133.1, 133.2),
    ("CH2O+", "theta_HCH (deg)", "2^2B2", "angle", 85.8, 81.9, 83.2),
    ("CH2O+", "Te (eV)", "1^2B2", "energy", 3.07, 3.25, 3.11),
    ("CH2O+", "Te (eV)", "1^2A1", "energy", 4.84, 5.11, 4.98),
    ("CH2O+", "Te (eV)", "2^2B2", "energy", 5.33, 5.52, 5.43),
]


def read_xyz(path):
    lines = [ln.split() for ln in path.read_text().splitlines()[2:] if ln.strip()]
    return np.array([row[1:4] for row in lines], dtype=float)


def measure_geometries():
    opt = HERE / "geometry/optimized"
    geom = {}
    for key in ("n2_ground", "n2_2Sigma_u"):
        xyz = read_xyz(opt / f"{key}_b3lyp.xyz")
        geom[key] = dict(r_NN=float(np.linalg.norm(xyz[1] - xyz[0])))
    for key in ("ch2o_ground", "ch2o_1B2", "ch2o_1A1", "ch2o_2B2"):
        xyz = read_xyz(opt / f"{key}_b3lyp.xyz")
        v_co = xyz[1] - xyz[0]
        v1, v2 = xyz[2] - xyz[0], xyz[3] - xyz[0]
        r_co = float(np.linalg.norm(v_co))
        r_ch = 0.5 * float(np.linalg.norm(v1) + np.linalg.norm(v2))
        ang = float(np.rad2deg(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))))
        geom[key] = dict(r_CO=r_co, r_CH=r_ch, theta_HCH=ang)
    return geom


def main():
    geom = measure_geometries()
    energies = json.loads((HERE / "results/doublet_energies.json").read_text())["states"]
    e_n2_0 = energies["n2_ground"]["energy_Eh"]
    e_ch2o_0 = energies["ch2o_ground"]["energy_Eh"]

    nttda_values = {
        ("N2+", "r_NN (A)", "1^2Sigma_g+"): geom["n2_ground"]["r_NN"],
        ("N2+", "r_NN (A)", "2^2Sigma_u+"): geom["n2_2Sigma_u"]["r_NN"],
        ("N2+", "Te (eV)", "2^2Sigma_u+"): (energies["n2_2Sigma_u"]["energy_Eh"] - e_n2_0) * HARTREE2EV,
        ("CH2O+", "r_CO (A)", "1^2B1"): geom["ch2o_ground"]["r_CO"],
        ("CH2O+", "r_CO (A)", "1^2B2"): geom["ch2o_1B2"]["r_CO"],
        ("CH2O+", "r_CO (A)", "1^2A1"): geom["ch2o_1A1"]["r_CO"],
        ("CH2O+", "r_CO (A)", "2^2B2"): geom["ch2o_2B2"]["r_CO"],
        ("CH2O+", "r_CH (A)", "1^2B1"): geom["ch2o_ground"]["r_CH"],
        ("CH2O+", "r_CH (A)", "1^2B2"): geom["ch2o_1B2"]["r_CH"],
        ("CH2O+", "r_CH (A)", "1^2A1"): geom["ch2o_1A1"]["r_CH"],
        ("CH2O+", "r_CH (A)", "2^2B2"): geom["ch2o_2B2"]["r_CH"],
        ("CH2O+", "theta_HCH (deg)", "1^2B1"): geom["ch2o_ground"]["theta_HCH"],
        ("CH2O+", "theta_HCH (deg)", "1^2B2"): geom["ch2o_1B2"]["theta_HCH"],
        ("CH2O+", "theta_HCH (deg)", "1^2A1"): geom["ch2o_1A1"]["theta_HCH"],
        ("CH2O+", "theta_HCH (deg)", "2^2B2"): geom["ch2o_2B2"]["theta_HCH"],
        ("CH2O+", "Te (eV)", "1^2B2"): (energies["ch2o_1B2"]["energy_Eh"] - e_ch2o_0) * HARTREE2EV,
        ("CH2O+", "Te (eV)", "1^2A1"): (energies["ch2o_1A1"]["energy_Eh"] - e_ch2o_0) * HARTREE2EV,
        ("CH2O+", "Te (eV)", "2^2B2"): (energies["ch2o_2B2"]["energy_Eh"] - e_ch2o_0) * HARTREE2EV,
    }

    out = HERE / "results/table3_doublets.csv"
    errors = {"length": [], "angle": [], "energy": []}
    print("Table 3. Doublet geometries and adiabatic excitation energies (B3LYP/aug-cc-pVTZ)")
    print(f"{'System':<6} {'Quantity':<16} {'State':<12} {'MRCI':>7} {'U-TDDFT':>8} {'X-TDDFT':>8} {'NT-TDA':>8}")
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("system", "quantity", "state", "ic_MRCISD_Q", "U_TDDFT", "X_TDDFT", "NT_TDA"))
        for sys_name, qty, state, group, mrci, utd, xtd in BENCHMARKS:
            val = nttda_values[(sys_name, qty, state)]
            dec = 3 if group == "length" else (1 if group == "angle" else 2)
            val_r = round(val, dec)
            errors[group].append((abs(utd - mrci), abs(xtd - mrci), abs(val_r - mrci)))
            writer.writerow((sys_name, qty, state, mrci, utd, xtd, f"{val:.6f}"))
            print(
                f"{sys_name:<6} {qty:<16} {state:<12} "
                f"{mrci:7.{dec}f} {utd:8.{dec}f} {xtd:8.{dec}f} {val:8.{dec}f}"
            )

    print("\nMean absolute errors relative to ic-MRCISD+Q (rounded printed values):")
    for group, label, dec in (
        ("length", "Bond lengths (10, A)", 3),
        ("angle", "Bond angles (4, deg)", 1),
        ("energy", "Te (4, eV)", 2),
    ):
        arr = np.asarray(errors[group])
        u_mae, x_mae, n_mae = arr.mean(axis=0)
        print(f"  {label:<24} U-TDDFT={u_mae:.{dec}f}  X-TDDFT={x_mae:.{dec}f}  NT-TDA={n_mae:.{dec}f}")
    print("\nReference values: Wang et al., J. Chem. Phys. 2020, 153, 164109 (Tables I-VI).")


if __name__ == "__main__":
    main()

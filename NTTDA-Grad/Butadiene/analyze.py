"""Measure the SI geometries and reproduce main-text Table 2."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STATES = ("1Ag", "2Ag")
FUNCTIONALS = ("pbe0", "b3lyp")
CASPT2 = {
    "1Ag": (1.348, 1.454, 1.348, +0.106),
    "2Ag": (1.500, 1.401, 1.500, -0.099),
}
MAZUR = {
    "1Ag": [("KS", 1.336, 1.452, 1.336, +0.116)],
    "2Ag": [("TDA", 1.407, 1.442, 1.407, +0.035), ("DTDA", 1.456, 1.412, 1.456, -0.044)],
}


def read_xyz(path):
    lines = path.read_text().splitlines()
    atoms = [line.split() for line in lines[2:] if line.strip()]
    symbols = [row[0] for row in atoms]
    if int(lines[0]) != 10 or symbols != ["C"] * 4 + ["H"] * 6:
        raise ValueError(f"Expected ordered C4H6 XYZ: {path}")
    return symbols, np.array([row[1:4] for row in atoms], dtype=float)


def bond_metrics(coords):
    bonds = np.linalg.norm(np.diff(coords[:4], axis=0), axis=1)
    return bonds.tolist(), float(bonds[1] - (bonds[0] + bonds[2]) / 2)


def main():
    rows = []
    for state in STATES:
        rows.append((state, "CASPT2", "—", *CASPT2[state]))
        rows.extend((state, method, "PBE0", *values) for method, *values in MAZUR[state])
        for xc in FUNCTIONALS:
            stem = f"butadiene_{state}_{xc}"
            _, coords = read_xyz(HERE / f"geometry/optimized/{stem}.xyz")
            bonds, bla = bond_metrics(coords)
            rows.append((state, "NT-TDA", xc.upper(), *bonds, bla))
    out = HERE / "results/table2_butadiene.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("state", "method", "functional", "C1-C2_A", "C2-C3_A", "C3-C4_A", "BLA_A"))
        writer.writerows(rows)

    print("Table 2. C–C bond lengths and BLA (Å)")
    print(f"{'State':<5} {'Method':<7} {'XC':<6} {'1–2':>7} {'2–3':>7} {'3–4':>7} {'BLA':>8}")
    for state, method, xc, r12, r23, r34, bla in rows:
        print(f"{state:<5} {method:<7} {xc:<6} {r12:7.3f} {r23:7.3f} {r34:7.3f} {bla:+8.3f}")
    print("\nCASPT2: Page & Olivucci, J. Comput. Chem. 2003, 24, 298; "
          "Boggio-Pasqua et al., J. Phys. Chem. A 2004, 108, 7035.")
    print("KS/TDA/DTDA, PBE0/6-311++G**: Mazur et al., J. Chem. Theory Comput. 2011, 7, 1348, Table IV.")
    for state in STATES:
        for xc in FUNCTIONALS:
            path = HERE / f"results/butadiene_{state}_{xc}.json"
            if path.exists():
                row = json.loads(path.read_text())
                print(f"{state} {xc.upper()} endpoint: root {row['selected_root']}, "
                      f"max|g| = {row['gradient_max_Eh_bohr']:.3e} Eh/Bohr")


if __name__ == "__main__":
    main()

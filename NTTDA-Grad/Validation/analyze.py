"""Print Appendix B Table 13 and SI Tables S1–S2."""
import json
from pathlib import Path

from hydrogen_saoscf import print_table

HERE = Path(__file__).resolve().parent


def main():
    results = HERE / "results"
    print("Appendix B, Table 13 and accompanying excitation energies")
    print_table(json.loads((results / "hydrogen_saoscf.json").read_text()))
    cases = json.loads((results / "odd_electron_fd.json").read_text())["cases"]
    print("\nSI Table S1 (Eh/Bohr)")
    print(f"{'State':<18} {'Basis':<12} {'Analytic':>14} {'Numerical':>14} {'Abs. error':>12}")
    for row in cases.values():
        print(f"{row['label']:<18} {row['basis']:<12} {row['analytic']:14.9f} "
              f"{row['numerical']:14.9f} {row['absolute_error']:12.2e}")
    if "ch2o_1b2" in cases:
        row = cases["ch2o_1b2"]
        print("\nSI Table S2 (coordinates in angstrom and dimensionless direction)")
        print(f"{'Atom':<5} {'y':>12} {'z':>12} {'u_y':>12} {'u_z':>12}")
        for i, (atom, (_, y, z)) in enumerate(zip(row["atoms"], row["coords_angstrom"])):
            _, uy, uz = row["direction"][3*i:3*i+3]
            print(f"{atom:<5} {y:12.6f} {z:12.6f} {uy:12.6f} {uz:12.6f}")


if __name__ == "__main__":
    main()

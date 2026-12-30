"""Reproduce main-text Table 4 from archived N2+ doublet and quartet results."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FUNCTIONALS = ("BLYP", "PBE", "TPSS", "B3LYP", "PBE0", "BHANDHLYP", "CAM-B3LYP")
HARTREE2EV = 27.211386245988
CM1_TO_EV = 1.0 / 8065.54393734921  # CODATA 2018

# ic-MRCISD+Q/aug-cc-pCV5Z-DK from Table 1 of Qin et al., JQSRT 2021, 260, 107462.
MRCI_RD = 1.1169
MRCI_RQ = 1.3498
MRCI_TE_CM1 = 39380.57
MRCI_TE_EV = MRCI_TE_CM1 * CM1_TO_EV


def bond_from_xyz(path):
    lines = [ln.split() for ln in path.read_text().splitlines()[2:] if ln.strip()]
    coords = np.array([row[1:4] for row in lines], dtype=float)
    return float(np.linalg.norm(coords[1] - coords[0]))


def main():
    raw = {row["xc"]: row for row in csv.DictReader((HERE / "results/quartet.csv").open())}
    out = HERE / "results/table4_n2_quartet.csv"
    print("Table 4. N2+ equilibrium bond lengths (A) and adiabatic Te (eV) at aug-cc-pVTZ")
    print(f"{'Method':<12} {'r_D (A)':>9} {'r_Q (A)':>9} {'Te (eV)':>9}")
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "rD_A", "rQ_A", "ED_Eh", "EQ_Eh", "Te_eV"))
        for xc in FUNCTIONALS:
            row = raw[xc]
            rd_xyz = bond_from_xyz(HERE / f"geometry/optimized/N2plus_doublet_{xc}.xyz")
            rq_xyz = bond_from_xyz(HERE / f"geometry/optimized/N2plus_quartet_{xc}.xyz")
            rd_csv, rq_csv = float(row["rD_A"]), float(row["rQ_A"])
            if abs(rd_xyz - rd_csv) > 1e-6 or abs(rq_xyz - rq_csv) > 1e-6:
                raise ValueError(f"XYZ vs CSV bond length mismatch for {xc}")
            ed, eq = float(row["ED_Eh"]), float(row["EQ_Eh"])
            te = (eq - ed) * HARTREE2EV
            writer.writerow((xc, f"{rd_xyz:.6f}", f"{rq_xyz:.6f}", f"{ed:.12f}", f"{eq:.12f}", f"{te:.6f}"))
            print(f"{xc:<12} {rd_xyz:9.3f} {rq_xyz:9.3f} {te:9.3f}")
        writer.writerow(("ic-MRCISD+Q", f"{MRCI_RD:.4f}", f"{MRCI_RQ:.4f}", "", "", f"{MRCI_TE_EV:.3f}"))
        print(f"{'ic-MRCISD+Q':<12} {MRCI_RD:9.4f} {MRCI_RQ:9.4f} {MRCI_TE_EV:9.3f}")
    print("\nBenchmark: Qin et al., J. Quant. Spectrosc. Radiat. Transfer 2021, 260, 107462 (Table 1; Te = 39380.57 cm^-1).")


if __name__ == "__main__":
    main()

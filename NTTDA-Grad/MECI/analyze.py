"""Reproduce main-text Table 5 (intersection energies, all-atom RMSDs vs MRCISD, and MAEs)."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HARTREE2EV = 27.211386245988
FUNCTIONALS = ("BHANDHLYP", "B3LYP", "TPSS")
ORDER = (
    ("ethylene_tw_pyr", "Ethylene, twisted", "ethylene"),
    ("ethylene_ethylidene", "Ethylene, ethylidene", "ethylene"),
    ("methyliminium_tw_bla", "Methyliminium, twisted", "methyliminium"),
    ("methyliminium_methylimine", "Methyliminium, methylimine", "methyliminium"),
    ("psb3_tw_bla", "PSB3, twisted", "PSB3"),
    ("styrene_tw_pyr1", "Styrene, CI1", "styrene"),
    ("styrene_tw_pyr2", "Styrene, CI2", "styrene"),
)


def read_xyz(path):
    lines = [ln.split() for ln in path.read_text().splitlines()[2:] if ln.strip()]
    return [row[0] for row in lines], np.array([row[1:4] for row in lines], dtype=float)


def kabsch_rmsd(coords_a, coords_b):
    """All-atom RMSD after optimal translation and proper rotation (det R = +1)."""
    a = coords_a - coords_a.mean(axis=0)
    b = coords_b - coords_b.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    rot = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    return float(np.sqrt(np.mean(np.sum((a @ rot - b) ** 2, axis=1))))


def main():
    raw = {(r["structure"], r["xc"]): r for r in csv.DictReader((HERE / "results/intersections.csv").open())}
    fc_refs = {(r["name"], r["xc"]): float(r["reference_energy_Eh"])
               for r in csv.DictReader((HERE / "results/fc_references.csv").open())}

    out_rows = []
    rmsd_by_xc = {xc: [] for xc in FUNCTIONALS}
    print("Table 5. S0/S1 intersection relative energies (eV) and all-atom RMSDs (A) vs MRCISD/6-31+G**")
    print(f"{'Structure':<28} {'MRCI':>6} {'BH&H':>6} {'B3L':>6} {'TPSS':>6} | {'BH&H':>7} {'B3L':>7} {'TPSS':>7}")
    for key, label, mol in ORDER:
        ref_syms, ref_xyz = read_xyz(HERE / f"geometry/reference_mrcisd/{key}.xyz")
        mrci_ev = float(raw[(key, "BHANDHLYP")]["MRCISD_relative_eV"])
        de_list, rmsd_list = [], []
        for xc in FUNCTIONALS:
            row = raw[(key, xc)]
            syms, xyz = read_xyz(HERE / f"geometry/meci_optimized/{key}_{xc.lower()}.xyz")
            if syms != ref_syms:
                raise ValueError(f"Atom order mismatch for {key} {xc}")
            rmsd = kabsch_rmsd(xyz, ref_xyz)
            if abs(rmsd - float(row["RMSD_A"])) > 5e-5:
                raise ValueError(f"RMSD mismatch for {key} {xc}: {rmsd} vs {row['RMSD_A']}")
            e0_fc = fc_refs[(mol, xc)]
            if abs(e0_fc - float(row["E0_FC_Eh"])) > 1e-10:
                raise ValueError(f"FC reference mismatch for {key} {xc}")
            e_ci = 0.5 * (float(row["E0_Eh"]) + float(row["E1_Eh"]))
            de_ev = (e_ci - e0_fc) * HARTREE2EV
            de_list.append(de_ev)
            rmsd_list.append(rmsd)
            rmsd_by_xc[xc].append(rmsd)
            out_rows.append(dict(
                structure=key, label=label, xc=xc, MRCISD_dE_eV=mrci_ev,
                dE_CI_eV=f"{de_ev:.6f}", RMSD_A=f"{rmsd:.6f}",
                gap_Eh=row["E1_Eh"] and f"{float(row['E1_Eh']) - float(row['E0_Eh']):.6e}",
                sigma=row["sigma"], gradmax_Eh_bohr=row["gradmax_Eh_bohr"],
            ))
        print(
            f"{label:<28} {mrci_ev:6.2f} {de_list[0]:6.2f} {de_list[1]:6.2f} {de_list[2]:6.2f} | "
            f"{rmsd_list[0]:7.4f} {rmsd_list[1]:7.4f} {rmsd_list[2]:7.4f}"
        )

    maes = [float(np.mean(rmsd_by_xc[xc])) for xc in FUNCTIONALS]
    print("-" * 80)
    print(f"{'MAE (seven intersections)':<55} | {maes[0]:7.4f} {maes[1]:7.4f} {maes[2]:7.4f}")

    out = HERE / "results/table5_meci.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print("\nMRCISD/6-31+G** reference geometries and energies: Nikiforov et al., J. Chem. Phys. 2014, 141, 124122 (Table I).")


if __name__ == "__main__":
    main()

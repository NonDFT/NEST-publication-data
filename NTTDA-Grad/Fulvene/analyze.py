"""Reproduce main-text Tables 6 and 7 for Fulvene."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HARTREE2EV = 27.211386245988
FUNCTIONALS = (
    ("PBE", "pbe"),
    ("TPSS", "tpss"),
    ("B3LYP", "b3lyp"),
    ("BHANDHLYP", "bhhlyp"),
    ("CAM-B3LYP", "camb3lyp"),
    ("M06-2X", "m06-2x"),
)

# XMS-CASPT2(6,6)/ANO-L-DZ energies (eV) from Segarra-Marti & Bearpark, JCTC 2026 (Table 1).
XMS_REF = {
    "S0": (0.00, 0.90, 2.38, 3.01, 0.63),
    "S1": (3.25, 2.38, 2.38, 3.01, 0.63),
}


def read_xyz(path):
    lines = [ln.split() for ln in path.read_text().splitlines()[2:] if ln.strip()]
    return [row[0] for row in lines], np.array([row[1:4] for row in lines], dtype=float)


def exocyclic_metrics(coords):
    """Return r(C1-C6) in A and |phi| = |dihedral(C2-C1-C6-H8)| in deg."""
    r16 = float(np.linalg.norm(coords[5] - coords[0]))
    p = coords[[1, 0, 5, 7]]
    b0, b1, b2 = p[0] - p[1], p[2] - p[1], p[3] - p[2]
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    phi = abs(float(np.rad2deg(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))))
    return r16, phi


def carbon_rmsd(coords_a, coords_b):
    """RMSD over the six carbon atoms (indices 0..5) after rigid alignment (det R = +1)."""
    a = coords_a[:6] - coords_a[:6].mean(axis=0)
    b = coords_b[:6] - coords_b[:6].mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    rot = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    return float(np.sqrt(np.mean(np.sum((a @ rot - b) ** 2, axis=1))))


def main():
    ref_planar = read_xyz(HERE / "geometry/reference_mscaspt2/ci_planar.xyz")[1]
    ref_free = read_xyz(HERE / "geometry/reference_mscaspt2/ci_free.xyz")[1]

    # Table 6
    t6_rows = []
    print("Table 6. Fulvene S0/S1 intersection geometries (NT-TDA/def2-SVP vs MS-CASPT2(6,6)/def2-SVP)")
    print(f"{'Kind':<16} {'Method':<16} {'r(C1-C6) A':>11} {'|phi| deg':>10} {'C6 RMSD A':>10}")
    for kind, label, ref_xyz in (
        ("ci_torsion", "Constrained CI", ref_planar),
        ("ci_free", "Free CI", ref_free),
    ):
        r_ref, phi_ref = exocyclic_metrics(ref_xyz)
        print(f"{label:<16} {'MS-CASPT2(6,6)':<16} {r_ref:11.3f} {phi_ref:10.1f} {'---':>10}")
        t6_rows.append((kind, "MS-CASPT2(6,6)", f"{r_ref:.6f}", f"{phi_ref:.4f}", ""))
        for xc, tag in FUNCTIONALS:
            xyz = read_xyz(HERE / f"geometry/optimized/{tag}_{kind}.xyz")[1]
            r16, phi = exocyclic_metrics(xyz)
            rmsd = carbon_rmsd(xyz, ref_xyz)
            print(f"{label:<16} {xc:<16} {r16:11.3f} {phi:10.1f} {rmsd:10.4f}")
            t6_rows.append((kind, xc, f"{r16:.6f}", f"{phi:.4f}", f"{rmsd:.6f}"))

    with (HERE / "results/table6_fulvene_geometries.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("kind", "method", "r_C1C6_A", "abs_phi_deg", "C6_RMSD_A"))
        w.writerows(t6_rows)

    # Table 7
    ci_raw = {(r["xc"], r["structure"]): (float(r["E0_Eh"]), float(r["E1_Eh"]))
              for r in csv.DictReader((HERE / "results/fulvene.csv").open())}
    min_raw = {(r["xc"], r["structure"]): (float(r["E0_Eh"]), float(r["E1_Eh"]))
               for r in csv.DictReader((HERE / "results/fulvene_minima.csv").open())}

    t7_rows = []
    print("\nTable 7. Fulvene singlet-state relative energies (eV, relative to S0 minimum)")
    print(f"{'Method':<16} {'State':<5} {'S0 min':>7} {'S1 min':>7} {'Free CI':>8} {'Planar':>8} {'Diff':>7}")
    for st in ("S0", "S1"):
        vals = XMS_REF[st]
        print(f"{'XMS-CASPT2(6,6)':<16} {st:<5} {vals[0]:7.2f} {vals[1]:7.2f} {vals[2]:8.2f} {vals[3]:8.2f} {vals[4]:7.2f}")
        t7_rows.append(("XMS-CASPT2(6,6)", st, *vals))
    for xc, _ in FUNCTIONALS:
        e_s0_min = min_raw[(xc, "s0")]
        e_s1_min = min_raw[(xc, "s1")]
        e_free = ci_raw[(xc, "ci_free")]
        e_plan = ci_raw[(xc, "ci_torsion")]
        e0 = e_s0_min[0]
        for idx, st in enumerate(("S0", "S1")):
            v_s0 = (e_s0_min[idx] - e0) * HARTREE2EV
            v_s1 = (e_s1_min[idx] - e0) * HARTREE2EV
            v_fr = (e_free[idx] - e0) * HARTREE2EV
            v_pl = (e_plan[idx] - e0) * HARTREE2EV
            diff = v_pl - v_fr
            print(f"{xc:<16} {st:<5} {v_s0:7.2f} {v_s1:7.2f} {v_fr:8.2f} {v_pl:8.2f} {diff:7.2f}")
            t7_rows.append((xc, st, f"{v_s0:.6f}", f"{v_s1:.6f}", f"{v_fr:.6f}", f"{v_pl:.6f}", f"{diff:.6f}"))

    with (HERE / "results/table7_fulvene_energies.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("method", "state", "S0_min_eV", "S1_min_eV", "Free_MECI_eV", "Planar_MECI_eV", "Planar_minus_Free_eV"))
        w.writerows(t7_rows)

    print("\nBenchmarks: MS-CASPT2(6,6)/def2-SVP geometries from Huang et al., J. Chem. Theory Comput. 2025;")
    print("XMS-CASPT2(6,6)/ANO-L-DZ energies from Segarra-Marti & Bearpark, J. Chem. Theory Comput. 2026.")


if __name__ == "__main__":
    main()

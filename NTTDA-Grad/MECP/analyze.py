"""Reproduce main-text Tables 8-9 and SI Table S3 from archived geometries and seam diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HARTREE2EV = 27.211386245988
XCS_HCOH = ("PBE", "TPSS", "B3LYP", "PBE0", "BHANDHLYP", "CAM-B3LYP")
XCS_CATION = ("PBE", "TPSS", "B3LYP", "PBE0", "CAM-B3LYP", "BHANDHLYP")

# Literature benchmarks for HCOH S0/T1 MECP: Shepler et al., J. Phys. Chem. A 2008, 112, 13267.
HCOH_BENCHMARKS = (
    ("MRCI+Q", 1.344, 1.093, 0.968, 122.9, 110.7, 119.6),
    ("EOM-CCSD(dT)", 1.346, 1.090, 0.968, 124.0, 110.4, 111.5),
)


def read_xyz(path):
    lines = [ln.split() for ln in path.read_text().splitlines()[2:] if ln.strip()]
    return np.array([r[1:4] for r in lines], dtype=float)


def angle_deg(u, v):
    cos = np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0)
    return float(np.rad2deg(np.arccos(cos)))


def dihedral_deg(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return abs(float(np.rad2deg(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))))


def hcoh_metrics(xyz):
    # Atom order: C(0), O(1), H_C(2), H_O(3)
    r_co = float(np.linalg.norm(xyz[1] - xyz[0]))
    r_ch = float(np.linalg.norm(xyz[2] - xyz[0]))
    r_oh = float(np.linalg.norm(xyz[3] - xyz[1]))
    a_hco = angle_deg(xyz[2] - xyz[0], xyz[1] - xyz[0])
    a_coh = angle_deg(xyz[0] - xyz[1], xyz[3] - xyz[1])
    tau = dihedral_deg(xyz[2], xyz[0], xyz[1], xyz[3])
    return r_co, r_ch, r_oh, a_hco, a_coh, tau


def ch2oplus_metrics(xyz):
    # Atom order: C(0), O(1), H1(2), H2(3)
    v_co = xyz[1] - xyz[0]
    v_h1 = xyz[2] - xyz[0]
    v_h2 = xyz[3] - xyz[0]
    r_co = float(np.linalg.norm(v_co))
    r_ch = 0.5 * float(np.linalg.norm(v_h1) + np.linalg.norm(v_h2))
    a_hco = 0.5 * (angle_deg(v_h1, v_co) + angle_deg(v_h2, v_co))
    a_hch = angle_deg(v_h1, v_h2)
    # Out-of-plane angle between C-O bond and CH2 plane (angle from CH2 plane).
    normal = np.cross(v_h1, v_h2)
    normal /= np.linalg.norm(normal)
    sin_oop = min(1.0, abs(float(np.dot(v_co / r_co, normal))))
    theta_oop = float(np.rad2deg(np.arcsin(sin_oop)))
    return r_co, r_ch, a_hco, a_hch, theta_oop


def reconstruct_seam_check(json_path):
    """Independently reconstruct gap, projected gradient norm, and 5D seam Hessian from JSON."""
    obj = json.loads(json_path.read_text())
    pts = obj["points"]
    c = pts["center"]
    e = np.asarray(c["energies_Eh"], dtype=float)
    g = np.asarray(c["gradients_Eh_A"], dtype=float)
    n = g[0] - g[1]
    lam = float((g.mean(axis=0) @ n) / (n @ n))
    w = np.array([0.5 - lam, 0.5 + lam])
    pnorm = float(np.linalg.norm(w @ g))
    u = np.asarray(obj["tangent_basis"], dtype=float)
    cols = []
    for i in range(1, 6):
        gp = np.asarray(pts[f"t{i}_+0.002"]["gradients_Eh_A"], dtype=float)
        gm = np.asarray(pts[f"t{i}_-0.002"]["gradients_Eh_A"], dtype=float)
        cols.append(w @ (gp - gm) @ u / 0.004)
    hess = np.array(cols).T
    kvals = np.linalg.eigvalsh(0.5 * (hess + hess.T))
    return dict(
        EA_Eh=float(e[0]), EB_Eh=float(e[1]),
        gap_Eh=float(e[0] - e[1]), projected_norm_Eh_A=pnorm,
        k1=float(kvals[0]), kvals=kvals.tolist(),
    )


def load_seam_checks(seam_dir=None):
    """Load level-4 atom-centered seam diagnostics from JSONs (if provided) or seam-checks.csv."""
    if seam_dir is not None:
        out = {}
        for sys_key, prefix in (("CH2O", "HCOH"), ("CH2O+", "CH2Oplus")):
            for xc in XCS_HCOH:
                out[(sys_key, xc)] = reconstruct_seam_check(seam_dir / f"{prefix}_{xc}_level4.json")
        return out
    out = {}
    with (HERE / "results/seam-checks.csv").open() as f:
        for row in csv.DictReader(f):
            if int(row["grid_level"]) == 4 and row["fixed_grid"] == "False":
                out[(row["system"], row["xc"])] = dict(
                    EA_Eh=float(row["EA_Eh"]),
                    EB_Eh=float(row["EB_Eh"]),
                    gap_Eh=float(row["signed_gap_Eh"]),
                    projected_norm_Eh_A=float(row["projected_norm_Eh_A"]),
                    k1=float(row["k1"]),
                )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seam-dir", type=Path, help="Optional directory of check_curvature.py JSON outputs")
    args = parser.parse_args()

    refs = {(r["name"], r["xc"]): float(r["reference_energy_Eh"])
            for r in csv.DictReader((HERE / "results/ground_references.csv").open())}
    checks = load_seam_checks(args.seam_dir)

    # Table 8: HCOH S0/T1
    print("Table 8. S0/T1 MECPs of CH2O in the HCOH region (NT-TDA/cc-pVTZ, level-4 grid)")
    print(f"{'Method':<14} {'r_CO':>6} {'r_CH':>6} {'r_OH':>6} {'HCO':>6} {'COH':>6} {'|tau|':>6} {'dE_X/eV':>8}")
    t8_rows = []
    for name, rco, rch, roh, hco, coh, tau in HCOH_BENCHMARKS:
        print(f"{name:<14} {rco:6.3f} {rch:6.3f} {roh:6.3f} {hco:6.1f} {coh:6.1f} {tau:6.1f} {'---':>8}")
        t8_rows.append((name, rco, rch, roh, hco, coh, tau, ""))
    s3_rows = []
    for xc in XCS_HCOH:
        xyz = read_xyz(HERE / f"geometry/mecp_optimized/HCOH_ST_{xc}.xyz")
        rco, rch, roh, hco, coh, tau = hcoh_metrics(xyz)
        chk = checks[("CH2O", xc)]
        de_ev = (0.5 * (chk["EA_Eh"] + chk["EB_Eh"]) - refs[("CH2O", xc)]) * HARTREE2EV
        print(f"{xc:<14} {rco:6.3f} {rch:6.3f} {roh:6.3f} {hco:6.1f} {coh:6.1f} {tau:6.1f} {de_ev:8.2f}")
        t8_rows.append((xc, f"{rco:.6f}", f"{rch:.6f}", f"{roh:.6f}", f"{hco:.4f}", f"{coh:.4f}", f"{tau:.4f}", f"{de_ev:.6f}"))
        s3_rows.append(("HCOH", xc, abs(chk["gap_Eh"]), chk["projected_norm_Eh_A"], chk["k1"]))

    with (HERE / "results/table8_hcoh_mecp.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("method", "r_CO_A", "r_CH_A", "r_OH_A", "angle_HCO_deg", "angle_COH_deg", "abs_tau_deg", "dE_X_eV"))
        w.writerows(t8_rows)

    # Table 9: CH2O+ D/Q
    print("\nTable 9. Doublet-quartet MECPs of CH2O+ (NT-TDA/cc-pVTZ, level-4 grid)")
    print(f"{'Method':<14} {'r_CO':>6} {'r_CH':>6} {'HCO':>6} {'HCH':>6} {'oop':>6} {'dE_X/eV':>8}")
    t9_rows = []
    for xc in XCS_CATION:
        xyz = read_xyz(HERE / f"geometry/mecp_optimized/CH2Oplus_DQ_{xc}.xyz")
        rco, rch, hco, hch, oop = ch2oplus_metrics(xyz)
        chk = checks[("CH2O+", xc)]
        de_ev = (0.5 * (chk["EA_Eh"] + chk["EB_Eh"]) - refs[("CH2O+", xc)]) * HARTREE2EV
        print(f"{xc:<14} {rco:6.3f} {rch:6.3f} {hco:6.1f} {hch:6.1f} {oop:6.1f} {de_ev:8.2f}")
        t9_rows.append((xc, f"{rco:.6f}", f"{rch:.6f}", f"{hco:.4f}", f"{hch:.4f}", f"{oop:.4f}", f"{de_ev:.6f}"))
    for xc in XCS_HCOH:
        chk = checks[("CH2O+", xc)]
        s3_rows.append(("CH2O+", xc, abs(chk["gap_Eh"]), chk["projected_norm_Eh_A"], chk["k1"]))

    with (HERE / "results/table9_ch2oplus_mecp.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("method", "r_CO_A", "r_CH_A", "angle_HCO_deg", "angle_HCH_deg", "theta_oop_deg", "dE_X_eV"))
        w.writerows(t9_rows)

    # SI Table S3
    print("\nSI Table S3. Seam stationarity and smallest Hessian eigenvalue (cc-pVTZ, level-4 atom-centered grid)")
    print(f"{'System':<8} {'Functional':<12} {'|EA-EB| (Eh)':>14} {'||G_seam|| (Eh/A)':>18} {'k1 (Eh/A^2)':>13}")
    for sys_name, xc, gap, pnorm, k1 in s3_rows:
        print(f"{sys_name:<8} {xc:<12} {gap:14.2e} {pnorm:18.2e} {k1:13.6f}")
    print("\nTable 8 reference structures: Shepler et al., J. Phys. Chem. A 2008, 112, 13267.")


if __name__ == "__main__":
    main()

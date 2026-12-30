"""Optimize or verify N2+ doublet (X 2Sigma_g+) and quartet (a 4Sigma_u+) minima (Table 4)."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import nest
import numpy as np
import pyscf
from pyscf import gto, lib
from pyscf.data.nist import BOHR, HARTREE2EV
from pyscf.dft.numint import eval_ao
from pyscf.scf import hf, hf_symm
from pyscf.scf.addons import project_dm_nr2nr
from scipy.optimize import minimize
from nest.grad.nttda import _aligned_amplitudes

HERE = Path(__file__).resolve().parent
FUNCTIONALS = ("BLYP", "PBE", "TPSS", "B3LYP", "PBE0", "BHANDHLYP", "CAM-B3LYP")
BASIS = "aug-cc-pVTZ"
GRID_LEVEL = 5


def quartet_symmetry(td, root=0):
    """Evaluate inversion, axial rotation, and vertical reflection characters of a DeltaS=+1 root."""
    mf = td._scf
    c, occ = mf.mo_coeff, mf.mo_occ
    coords = np.random.default_rng(4).normal(size=(3000, 3)) * 1.5
    ao = eval_ao(mf.mol, coords)
    theta = 0.437
    ct, st = np.cos(theta), np.sin(theta)
    operators = {
        "inversion": -np.eye(3),
        "axial_rotation": np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]]),
        "vertical_reflection": np.diag([1.0, -1.0, 1.0]),
    }
    x = td.xy[root][0]
    chars = {}
    for label, op in operators.items():
        rotated = eval_ao(mf.mol, coords @ op)
        transform, _, rank, _ = np.linalg.lstsq(ao, rotated, rcond=None)
        if rank != ao.shape[1] or np.max(np.abs(ao @ transform - rotated)) > 1e-9:
            raise RuntimeError(f"Invalid AO transformation for {label}")
        mo = c.T @ mf.get_ovlp() @ transform @ c
        closed = mo[np.ix_(occ == 2, occ == 2)]
        virtual = mo[np.ix_(occ == 0, occ == 0)]
        open_phase = mo[occ == 1, :][:, occ == 1].item()
        chars[label] = float(open_phase * np.vdot(x, closed @ x @ virtual.T))
    return chars


def build_reference(r_angstrom, xc, previous_mf=None, keep_sigma_g_occ=False):
    mol = gto.M(
        atom=[("N", (0.0, 0.0, -0.5 * r_angstrom)), ("N", (0.0, 0.0, 0.5 * r_angstrom))],
        unit="Angstrom", basis=BASIS, charge=1, spin=1,
        symmetry="Dooh" if keep_sigma_g_occ else False, verbose=0, max_memory=4000,
    )
    mf = mol.ROKS(xc=xc).average_occ().set(
        conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=220, chkfile=None, small_rho_cutoff=0,
    )
    mf.grids.level = GRID_LEVEL
    if keep_sigma_g_occ:
        mf.set(level_shift=0.3, damp=0.3, diis_space=14)
        # Preserve the X 2Sigma_g+ reference occupations as N-N stretches.
        def occupations(energy, coeff):
            irreps = hf_symm.get_orbsym(mol, coeff)
            occ = np.zeros(len(energy))
            for irrep, closed, opened in (("A1g", 2, 1), ("A1u", 2, 0), ("E1ux", 1, 0), ("E1uy", 1, 0)):
                idx = np.flatnonzero(irreps == mol.irrep_id[mol.irrep_name.index(irrep)])
                order = idx[np.argsort(energy[idx])]
                occ[order[:closed]] = 2.0
                occ[order[closed:closed + opened]] = 1.0
            return occ

        mf.eig = lambda h, s, **kw: hf_symm.eig(mf, h, s)
        mf.get_occ = occupations
        full_grad = mf.get_grad

        def sym_grad(coeff, occ, fock=None):
            irreps = hf_symm.get_orbsym(mol, coeff)
            allowed = (irreps[:, None] == irreps)[hf.uniq_var_indices(occ)]
            return full_grad(coeff, occ, fock) * allowed

        mf.get_grad = sym_grad
    dm0 = None if previous_mf is None else project_dm_nr2nr(previous_mf.mol, previous_mf.make_rdm1(), mol)
    mf.kernel(dm0=dm0)
    if not mf.converged and not keep_sigma_g_occ:
        mf.set(level_shift=0.25, damp=0.3).kernel(dm0=dm0)
        if mf.converged:
            mf.set(level_shift=0.0, damp=0.0).kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"{xc} SAOSCF failed at r={r_angstrom:.6f} A")
    return mf


def evaluate_doublet(r_angstrom, xc, previous_mf=None):
    mf = build_reference(r_angstrom, xc, previous_mf=previous_mf, keep_sigma_g_occ=False)
    td = mf.NTTDA().set(deltaS=0, nobeta=False, nstates=4, conv_tol=1e-8, lindep=1e-20, max_cycle=240)
    td.kernel()
    if not td.converged[0]:
        raise RuntimeError(f"{xc} doublet NT-TDA did not converge")
    drv = td.Gradients().set(fixed_grid=True, cphf_conv_tol=1e-10, cphf_max_cycle=240)
    grad = np.asarray(drv.kernel(state=1), dtype=float)
    deriv = float((grad[1, 2] - grad[0, 2]) / 2.0)
    return mf, dict(
        distance_A=float(r_angstrom), energy_Eh=float(mf.e_tot + td.e[0]),
        excitation_Eh=float(td.e[0]), derivative_Eh_bohr=deriv,
    )


def evaluate_quartet(r_angstrom, xc, state_cache, with_gradient=True):
    mf = build_reference(r_angstrom, xc, previous_mf=state_cache.get("last_mf"), keep_sigma_g_occ=True)
    td = mf.NTTDA().set(deltaS=1, nobeta=False, nstates=8, conv_tol=1e-8, lindep=1e-20, max_cycle=240)
    td.kernel()
    if not np.all(td.converged):
        raise RuntimeError(f"{xc} quartet NT-TDA did not converge: {td.converged}")
    state_cache["last_mf"] = mf
    if "anchor_td" not in state_cache:
        anchor_root = next(
            (i for i in range(len(td.e))
             if np.allclose(list(quartet_symmetry(td, i).values()), (-1.0, 1.0, 1.0), atol=2e-5, rtol=0.0)),
            None,
        )
        if anchor_root is None:
            raise RuntimeError(f"{xc}: no a 4Sigma_u+ root found among lowest 8 states")
        state_cache["anchor_td"] = td
        state_cache["anchor_root"] = anchor_root
    anchor_td = state_cache["anchor_td"]
    anchor_vec = anchor_td.xy[state_cache["anchor_root"]][0].ravel()
    anchor_vec = anchor_vec / np.linalg.norm(anchor_vec)
    overlaps = np.abs(_aligned_amplitudes(anchor_td, td) @ anchor_vec)
    root = int(np.argmax(overlaps))
    if overlaps[root] < 0.7:
        raise RuntimeError(f"{xc}: lost quartet root at r={r_angstrom:.6f} A (max overlap {overlaps[root]:.4f})")
    row = dict(
        distance_A=float(r_angstrom), energy_Eh=float(mf.e_tot + td.e[root]),
        excitation_Eh=float(td.e[root]), selected_root=root + 1,
        overlap=float(overlaps[root]), symmetry=quartet_symmetry(td, root),
    )
    if with_gradient:
        drv = td.Gradients().set(fixed_grid=True, cphf_conv_tol=1e-10, cphf_max_cycle=240)
        drv.symmetrize = lambda grad, atmlst=None: grad
        grad = np.asarray(drv.kernel(state=root + 1), dtype=float)
        row["derivative_Eh_bohr"] = float((grad[1, 2] - grad[0, 2]) / 2.0)
    return row


def optimize_doublet(xc):
    cache = {"mf": None, "last": None}

    def objective(r_bohr):
        r_ang = float(r_bohr[0] * BOHR)
        mf, row = evaluate_doublet(r_ang, xc, cache["mf"])
        cache["mf"], cache["last"] = mf, row
        print(f"Doublet {xc} r={r_ang:.6f} A E={row['energy_Eh']:.10f} g={row['derivative_Eh_bohr']:+.3e}", flush=True)
        return row["energy_Eh"], np.array([row["derivative_Eh_bohr"]])

    res = minimize(objective, np.array([1.106 / BOHR]), method="BFGS", jac=True, options=dict(gtol=2e-5, maxiter=40))
    row = cache["last"]
    row["accepted"] = bool(res.success and abs(row["derivative_Eh_bohr"]) <= 2e-5)
    return row


def optimize_quartet(xc):
    cache = {}
    center = 1.32
    offsets = np.array([-0.03, -0.015, 0.0, 0.015, 0.03])
    energies = [evaluate_quartet(float(center + d), xc, cache, with_gradient=False)["energy_Eh"] for d in offsets]
    coeff = np.polynomial.polynomial.polyfit(offsets, np.array(energies) - min(energies), 4)
    roots = np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polyder(coeff))
    curv = np.polynomial.polynomial.polyder(coeff, 2)
    cands = [x.real for x in roots if abs(x.imag) < 1e-7 and offsets[0] < x.real < offsets[-1]
             and np.polynomial.polynomial.polyval(x.real, curv) > 0]
    if len(cands) != 1:
        raise RuntimeError(f"{xc}: failed to bracket quartet well: {energies}")
    r = float(center + cands[0])
    slope = float(BOHR * np.polynomial.polynomial.polyval(r - center, curv))
    prev = None
    for _ in range(8):
        row = evaluate_quartet(r, xc, cache, with_gradient=True)
        g = row["derivative_Eh_bohr"]
        print(f"Quartet {xc} r={r:.6f} A E={row['energy_Eh']:.10f} g={g:+.3e}", flush=True)
        if abs(g) <= 1e-6:
            break
        if prev is not None:
            secant = (g - prev[1]) / (r - prev[0])
            if secant > 0:
                slope = secant
        prev = (r, g)
        r -= float(np.clip(g / slope, -0.02, 0.02))
    else:
        raise RuntimeError(f"{xc}: quartet bond derivative did not converge below 1e-6")
    row["accepted"] = True
    return row


def read_bond_length(xyz_path):
    lines = [ln.split() for ln in xyz_path.read_text().splitlines()[2:] if ln.strip()]
    coords = np.array([row[1:4] for row in lines], dtype=float)
    return float(np.linalg.norm(coords[1] - coords[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xc", nargs="+", choices=FUNCTIONALS, default=list(FUNCTIONALS))
    parser.add_argument("--state", choices=("doublet", "quartet", "both"), default="both")
    parser.add_argument("--check-only", action="store_true", help="Evaluate archived optimized geometries.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    lib.num_threads(args.threads)

    out_dir = args.output or HERE / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    for xc in args.xc:
        t0 = perf_counter()
        result = dict(
            xc=xc, basis=BASIS, grid_level=GRID_LEVEL,
            nest_version=nest.__version__, pyscf_version=pyscf.__version__,
            check_only=args.check_only,
        )
        if args.state in ("doublet", "both"):
            if args.check_only:
                r_d = read_bond_length(HERE / f"geometry/optimized/N2plus_doublet_{xc}.xyz")
                _, result["doublet"] = evaluate_doublet(r_d, xc)
            else:
                result["doublet"] = optimize_doublet(xc)
        if args.state in ("quartet", "both"):
            if args.check_only:
                r_q = read_bond_length(HERE / f"geometry/optimized/N2plus_quartet_{xc}.xyz")
                result["quartet"] = evaluate_quartet(r_q, xc, {}, with_gradient=True)
            else:
                result["quartet"] = optimize_quartet(xc)
        if "doublet" in result and "quartet" in result:
            result["Te_eV"] = float((result["quartet"]["energy_Eh"] - result["doublet"]["energy_Eh"]) * HARTREE2EV)
        result["elapsed_seconds"] = perf_counter() - t0
        suffix = "_check" if args.check_only else "_run"
        path = out_dir / f"n2_quartet_{xc.lower()}{suffix}.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"Wrote {path} ({result['elapsed_seconds']:.1f} s)", flush=True)


if __name__ == "__main__":
    main()

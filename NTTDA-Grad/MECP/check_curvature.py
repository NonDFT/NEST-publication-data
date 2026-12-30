"""Verify first-order stationarity and 5D seam-Hessian curvature (SI Section S4, Table S3) with public NEST."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import nest
import numpy as np
import pyscf
from pyscf import gto, lib
from pyscf.data.nist import BOHR
from scipy.linalg import expm, null_space
from nest.grad.nttda import _aligned_amplitudes, ensemble

from optimize_mecp import BASIS, FUNCTIONALS, SPECS, SYMBOLS, read_xyz, seam_diagnostics, solve_channel, tight_diis

HERE = Path(__file__).resolve().parent
GTOL, ETOL = 1e-10, 1e-11
STEP_HESS = 0.002
STEPS_SOFT = (0.001, 0.002, 0.004)


def refine_orbitals(mf):
    """Tighten SAOSCF orbital gradient to <= 1e-10 using the SAO Hessian."""
    mf.converged = False
    for _ in range(3):
        td = mf.NTTDA()
        action, pairs = ensemble.make_hessian_transpose_action(td)
        fock = ensemble._fock_mo(mf)
        occ = mf.mo_occ
        rhs = np.array([(occ[p] - occ[q]) * fock[p, q] for p, q, _ in pairs])
        norm = float(np.linalg.norm(rhs))
        if not np.isfinite(norm) or norm > 1e-4:
            return False
        e0 = mf.energy_tot(dm=mf.make_rdm1())
        if norm > 1e-14:
            step = norm * ensemble.solve_zvector(action, pairs, td, rhs / norm, 1e-10, 150)
            if np.linalg.norm(step) > 1e-3:
                return False
            mf.mo_coeff = mf.mo_coeff @ expm(ensemble._rotation_matrix(step, pairs, len(occ)))
        dm = mf.make_rdm1()
        f = mf.get_fock(dm=dm, level_shift_factor=0)
        new_norm = float(np.linalg.norm(mf.get_grad(mf.mo_coeff, occ, f)))
        e1 = mf.energy_tot(dm=dm)
        if new_norm <= GTOL and abs(e1 - e0) < ETOL:
            mf.mo_energy, mf.mo_coeff = mf.canonicalize(mf.mo_coeff, occ, f)
            mf.converged = True
            mf.e_tot = e1
            mf._finalize()
            return True
    return False


def strict_reference(mol, xc, grid_level, previous_mf=None, fixed_grid=False):
    mf = mol.ROKS(xc=xc).average_occ().set(small_rho_cutoff=0)
    mf.grids.level = grid_level
    if fixed_grid and previous_mf is not None:
        mf.grids.coords = previous_mf.grids.coords.copy()
        mf.grids.weights = previous_mf.grids.weights.copy()
        mf.grids.non0tab = None
    if mf._numint.rsh_and_hybrid_coeff(xc, mol.spin)[0]:
        mf.direct_scf = True

    if previous_mf is None:
        seed = mol.ROKS(xc="B3LYP").average_occ().set(small_rho_cutoff=0)
        seed.grids.level = grid_level
        if not tight_diis(seed, None, 0.2):
            tight_diis(seed, seed.make_rdm1(), 0.2, fixed_seed=seed)
        dm0 = seed.make_rdm1()
        ok = tight_diis(mf, dm0, 0.3, fixed_seed=seed, gtol=GTOL, diis_gtol=GTOL, etol=ETOL)
    else:
        dm0 = previous_mf.make_rdm1()
        ok = tight_diis(mf, dm0, 0.3, fixed_seed=previous_mf, gtol=GTOL, diis_gtol=GTOL, etol=ETOL)
    if not ok:
        ok = refine_orbitals(mf)
    fock = mf.get_fock(dm=mf.make_rdm1(), level_shift_factor=0)
    orb_norm = float(np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, fock)))
    if not (ok and mf.converged and orb_norm <= GTOL):
        raise RuntimeError(f"Strict SAOSCF failed: |g_orb|={orb_norm:.3e}")
    return mf, orb_norm


def eval_point(system, xyz_a, xc, grid_level, previous=None, with_gradient=True, fixed_grid=False):
    spec = SPECS[system]
    mol = gto.M(
        atom=list(zip(SYMBOLS, xyz_a)), unit="Angstrom", charge=spec["charge"], spin=spec["spin"],
        basis=BASIS, symmetry=False, verbose=0, max_memory=8000,
    )
    prev_mf = None if previous is None else previous[0]._scf
    mf, orb_norm = strict_reference(mol, xc, grid_level, previous_mf=prev_mf, fixed_grid=fixed_grid)
    prior = (None, None) if previous is None else previous
    states = tuple(solve_channel(mf, ch, old, nroots=1) for ch, old in zip(spec["channels"], prior))
    energies = np.array([mf.e_tot + td.e[0] for td in states], dtype=float)
    grads = None
    if with_gradient:
        grads = np.array([
            np.asarray(td.Gradients().set(fixed_grid=True, cphf_conv_tol=1e-10).kernel(state=1)).ravel() / BOHR
            for td in states
        ])
    if previous is not None:
        s_ao = gto.intor_cross("int1e_ovlp", prev_mf.mol, mf.mol)
        orb_ovlps = [
            float(np.linalg.svd(prev_mf.mo_coeff[:, prev_mf.mo_occ == o].T @ s_ao @ mf.mo_coeff[:, mf.mo_occ == o], compute_uv=False).min())
            for o in (2, 1)
        ]
        root_ovlps = [float(abs(_aligned_amplitudes(old, new)[0] @ old.xy[0][0].ravel())) for old, new in zip(previous, states)]
        if min(orb_ovlps + root_ovlps) < 0.98:
            raise RuntimeError(f"Branch switch detected: orb={orb_ovlps}, root={root_ovlps}")
    return states, energies, grads, orb_norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=list(SPECS), required=True)
    parser.add_argument("--xc", choices=FUNCTIONALS, required=True)
    parser.add_argument("--grid", type=int, default=4, choices=(4, 5))
    parser.add_argument("--fixed-grid", action="store_true", help="Control mode with frozen central grid")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    lib.num_threads(args.threads)

    tag = "CH2Oplus_DQ" if args.system == "CH2O+" else "HCOH_ST"
    src = args.input or HERE / f"geometry/mecp_optimized/{tag}_{args.xc}.xyz"
    xyz = read_xyz(src)
    t0 = perf_counter()

    states0, e0, g0, orb0 = eval_point(args.system, xyz, args.xc, args.grid, None, True, args.fixed_grid)
    gap, pnorm, lam = seam_diagnostics(e0, g0)
    w = np.array([0.5 - lam, 0.5 + lam])
    normal = (g0[0] - g0[1]) / np.linalg.norm(g0[0] - g0[1])
    rigid = [np.tile(e, 4) for e in np.eye(3)] + [np.cross(e, xyz - xyz.mean(axis=0)).ravel() for e in np.eye(3)]
    tangent = null_space(np.vstack([*rigid, normal]))
    assert tangent.shape == (12, 5)

    cols = []
    for i in range(5):
        axis = tangent[:, i]
        _, _, gp, _ = eval_point(args.system, xyz + STEP_HESS * axis.reshape(4, 3), args.xc, args.grid, states0, True, args.fixed_grid)
        _, _, gm, _ = eval_point(args.system, xyz - STEP_HESS * axis.reshape(4, 3), args.xc, args.grid, states0, True, args.fixed_grid)
        cols.append(tangent.T @ (w @ ((gp - gm) / (2.0 * STEP_HESS))))
    hess = np.column_stack(cols)
    asym = float(np.max(np.abs(hess - hess.T)))
    kvals, evecs = np.linalg.eigh(0.5 * (hess + hess.T))
    soft = tangent @ evecs[:, 0]

    soft_curv = {}
    for h in STEPS_SOFT:
        _, ep, _, _ = eval_point(args.system, xyz + h * soft.reshape(4, 3), args.xc, args.grid, states0, False, args.fixed_grid)
        _, em, _, _ = eval_point(args.system, xyz - h * soft.reshape(4, 3), args.xc, args.grid, states0, False, args.fixed_grid)
        soft_curv[f"{h:.3f}"] = float(w @ ((ep - e0) + (em - e0)) / (h * h))

    out = args.output or HERE / "results" / f"seam_check_{tag}_{args.xc}_g{args.grid}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = dict(
        system=args.system, xc=args.xc, basis=BASIS, grid_level=args.grid, fixed_grid=args.fixed_grid,
        nest_version=nest.__version__, pyscf_version=pyscf.__version__,
        gap_Eh=gap, projected_gradient_Eh_A=pnorm, lagrange_multiplier=lam,
        eigenvalues_Eh_A2=kvals.tolist(), hessian_asymmetry_Eh_A2=asym,
        softest_energy_curvatures_Eh_A2=soft_curv, orbital_norm=orb0,
        elapsed_seconds=perf_counter() - t0,
    )
    out.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Seam check {args.system} {args.xc}: gap={gap:+.2e}, ||G||={pnorm:.2e}, k1={kvals[0]:.6f}, asym={asym:.2e}", flush=True)


if __name__ == "__main__":
    main()

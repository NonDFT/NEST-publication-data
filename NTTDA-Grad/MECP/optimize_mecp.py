"""Optimize or verify CH2O (S0/T1) and CH2O+ (D/Q) spin-crossing MECPs (Tables 8-9) with public NEST."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import nest
import numpy as np
import pyscf
from pyscf import gto, lib
from pyscf.data.nist import BOHR
from scipy.optimize import linear_sum_assignment, minimize
from nest.grad.nttda import _aligned_amplitudes
from nest.grad.nttda.common import orbital_spaces

HERE = Path(__file__).resolve().parent
FUNCTIONALS = ("PBE", "TPSS", "B3LYP", "PBE0", "BHANDHLYP", "CAM-B3LYP")
BASIS = "cc-pVTZ"
GRID_LEVEL = 4
SYMBOLS = ("C", "O", "H", "H")
SCF_ETOL = 1e-10
SCF_DIIS_GTOL = 1e-7
SCF_GTOL = 1e-6

SPECS = {
    "CH2O": dict(
        charge=0, spin=2, channels=(-1, 0),
        start=[1.38, 1.10, 0.97, 108.0, 108.0, 95.0],
        bounds=[(1.05, 2.30), (0.85, 1.85), (0.80, 1.85), (65.0, 170.0), (65.0, 170.0), (-180.0, 360.0)],
    ),
    "CH2O+": dict(
        charge=1, spin=1, channels=(0, 1),
        start=[1.42, 1.18, 1.12, 112.0, 122.0, 135.0],
        bounds=[(1.00, 2.40), (0.80, 2.00), (0.80, 2.00), (60.0, 172.0), (60.0, 172.0), (-180.0, 360.0)],
    ),
}


def internal_to_cartesian(system, q):
    """Map 6 internal coordinates (A, rad) to Cartesian coordinates (A) and Jacobian (12x6)."""
    xyz = np.zeros((4, 3))
    jac = np.zeros((4, 3, 6))
    if system == "CH2O+":
        co, ch1, ch2, hco1, hco2, tau = q
        xyz[1] = (0.0, 0.0, co)
        axis = np.array([0.0, 0.0, 1.0])
        r1 = np.array([1.0, 0.0, 0.0])
        r2 = np.array([np.cos(tau), np.sin(tau), 0.0])
        for idx, dist, ang, rad in ((2, ch1, hco1, r1), (3, ch2, hco2, r2)):
            unit = np.sin(ang) * rad + np.cos(ang) * axis
            xyz[idx] = dist * unit
            jac[idx, :, idx - 1] = unit
            jac[idx, :, idx + 1] = dist * (np.cos(ang) * rad - np.sin(ang) * axis)
        jac[1, 2, 0] = 1.0
        jac[3, :, 5] = ch2 * np.sin(hco2) * np.array([-np.sin(tau), np.cos(tau), 0.0])
    else:
        co, ch, oh, hco, coh, tau = q
        xyz[1] = (0.0, 0.0, co)
        xyz[2] = ch * np.array([np.sin(hco), 0.0, np.cos(hco)])
        rad = np.array([np.cos(tau), np.sin(tau), 0.0])
        oh_vec = np.sin(coh) * rad - np.cos(coh) * np.array([0.0, 0.0, 1.0])
        xyz[3] = xyz[1] + oh * oh_vec
        jac[[1, 3], 2, 0] = 1.0
        jac[2, :, 1] = xyz[2] / ch
        jac[3, :, 2] = oh_vec
        jac[2, :, 3] = ch * np.array([np.cos(hco), 0.0, -np.sin(hco)])
        jac[3, :, 4] = oh * (np.cos(coh) * rad + np.sin(coh) * np.array([0.0, 0.0, 1.0]))
        jac[3, :, 5] = oh * np.sin(coh) * np.array([-np.sin(tau), np.cos(tau), 0.0])
    return xyz, jac.reshape(12, 6)


def tight_diis(mf, dm0, shift, fixed_seed=None, gtol=SCF_GTOL, diis_gtol=SCF_DIIS_GTOL, etol=SCF_ETOL):
    delta_e = np.inf

    def converged(env):
        nonlocal delta_e
        delta_e = abs(env["e_tot"] - env["last_hf_e"])
        limit = gtol if mf.cycles and fixed_seed is None else diis_gtol
        return delta_e < etol and env["norm_gorb"] <= limit

    with patch.multiple(
        mf, conv_tol=etol, conv_tol_grad=diis_gtol, max_cycle=250, diis_space=16,
        chkfile=None, small_rho_cutoff=0, damp=0.0, level_shift=shift,
        check_convergence=converged, conv_check=fixed_seed is None,
    ):
        if fixed_seed is None:
            mf.kernel(dm0=dm0)
        else:
            seed_occ = fixed_seed.mo_occ
            occupied = seed_occ > 0
            proj = fixed_seed.mo_coeff[:, occupied].T @ mf.get_ovlp()

            def fixed_occ(mo_energy, mo_coeff):
                rows, cols = linear_sum_assignment(-(np.abs(proj @ mo_coeff) ** 2))
                occ = np.zeros_like(mo_energy)
                occ[cols] = seed_occ[occupied][rows]
                return occ

            with patch.object(mf, "get_occ", fixed_occ):
                mf.kernel(dm0=dm0)

        fock = mf.get_fock(dm=mf.make_rdm1(mf.mo_coeff, mf.mo_occ), level_shift_factor=0)
        norm = float(np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, fock)))
        mf.converged = bool(norm <= gtol and delta_e < etol)
        if mf.converged:
            mf.mo_energy, mf.mo_coeff = mf.canonicalize(mf.mo_coeff, mf.mo_occ, fock)
    return mf.converged


def converge_reference(mol, xc, grid_level, previous_mf=None):
    mf = mol.ROKS(xc=xc).average_occ().set(
        conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=200, chkfile=None, small_rho_cutoff=0,
    )
    mf.grids.level = grid_level
    dm0 = None if previous_mf is None else previous_mf.make_rdm1()
    if xc in ("PBE", "TPSS"):
        if previous_mf is not None:
            if tight_diis(mf, dm0, 0.3) or tight_diis(mf, dm0, 0.3, fixed_seed=previous_mf):
                return mf
        seed = mol.ROKS(xc="B3LYP").average_occ().set(small_rho_cutoff=0)
        seed.grids.level = grid_level
        if not tight_diis(seed, None, 0.2):
            if not tight_diis(seed, seed.make_rdm1(), 0.2, fixed_seed=seed):
                raise RuntimeError("B3LYP seed SAOSCF failed")
        sdm = seed.make_rdm1()
        for shift, fixed in ((0.3, None), (0.3, seed), (0.5, seed)):
            if tight_diis(mf, sdm, shift, fixed_seed=fixed):
                return mf
        raise RuntimeError(f"{xc} SAOSCF failed to converge")

    mf.kernel(dm0=dm0)
    if not mf.converged:
        mf.set(level_shift=0.2, damp=0.5, max_cycle=300).kernel(dm0=dm0)
        if mf.converged:
            mf.set(level_shift=0.0, damp=0.0).kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"{xc} SAOSCF failed to converge")
    return mf


def solve_channel(mf, channel, previous_td=None, nroots=1):
    td = mf.NTTDA().set(deltaS=channel, nobeta=False, conv_tol=1e-8, lindep=1e-20, nstates=nroots, max_cycle=180)
    warm = None if previous_td is None else _aligned_amplitudes(td, previous_td)
    scalar = None
    if channel == 0:
        sp = orbital_spaces(td)
        scalar = len(sp.closed) * (len(sp.open) + len(sp.virtual))

    def init_guess(diag):
        idx = list(np.argsort(diag)[:nroots + 3])
        if scalar is not None and scalar not in idx:
            idx.append(scalar)
        seeds = np.zeros((len(idx), len(diag)))
        seeds[np.arange(len(idx)), idx] = 1.0
        return seeds if warm is None else np.vstack((warm, seeds))

    td.init_guess = init_guess
    try:
        td.kernel()
    finally:
        del td.init_guess
    if len(td.e) != nroots or not np.all(td.converged):
        raise RuntimeError(f"DeltaS={channel} failed to converge: {td.converged}")
    return td


def evaluate_pair(system, xyz_a, xc, basis=BASIS, grid_level=GRID_LEVEL, previous=None, with_gradient=True):
    spec = SPECS[system]
    mol = gto.M(
        atom=list(zip(SYMBOLS, xyz_a)), unit="Angstrom", charge=spec["charge"], spin=spec["spin"],
        basis=basis, symmetry=False, verbose=0, max_memory=8000,
    )
    prev_mf = None if previous is None else previous[0]._scf
    mf = converge_reference(mol, xc, grid_level, previous_mf=prev_mf)
    prior = (None, None) if previous is None else previous
    states = tuple(solve_channel(mf, ch, old, nroots=1) for ch, old in zip(spec["channels"], prior))
    energies = np.array([mf.e_tot + td.e[0] for td in states], dtype=float)
    grads = None
    if with_gradient:
        grads = np.array([
            np.asarray(td.Gradients().set(fixed_grid=True, cphf_conv_tol=1e-10).kernel(state=1)).ravel() / BOHR
            for td in states
        ])
    return states, energies, grads


def seam_diagnostics(energies, grads):
    diff = grads[0] - grads[1]
    mean = grads.mean(axis=0)
    lam = float((mean @ diff) / (diff @ diff))
    proj = mean - lam * diff
    return float(energies[0] - energies[1]), float(np.linalg.norm(proj)), lam


def read_xyz(path):
    lines = [ln.split() for ln in path.read_text().splitlines()[2:] if ln.strip()]
    return np.array([r[1:4] for r in lines], dtype=float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=list(SPECS), required=True)
    parser.add_argument("--xc", choices=FUNCTIONALS, required=True)
    parser.add_argument("--input", type=Path, help="Optional XYZ (Angstrom) for --check-only")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--maxiter", type=int, default=60)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    lib.num_threads(args.threads)

    tag = "CH2Oplus_DQ" if args.system == "CH2O+" else "HCOH_ST"
    out = args.output or HERE / "results" / f"mecp_{tag}_{args.xc}{'_check' if args.check_only else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()

    if args.check_only:
        src = args.input or HERE / f"geometry/mecp_optimized/{tag}_{args.xc}.xyz"
        xyz_a = read_xyz(src)
        _, energies, grads = evaluate_pair(args.system, xyz_a, args.xc)
        gap, pnorm, lam = seam_diagnostics(energies, grads)
        data = dict(
            system=args.system, xc=args.xc, basis=BASIS, grid_level=GRID_LEVEL,
            nest_version=nest.__version__, pyscf_version=pyscf.__version__,
            energies_Eh=energies.tolist(), gap_Eh=gap, projected_gradient_Eh_A=pnorm,
            lagrange_multiplier=lam, accepted=bool(abs(gap) < 1e-7 and pnorm < 1e-4),
            check_only=True, elapsed_seconds=perf_counter() - t0,
        )
        out.write_text(json.dumps(data, indent=2) + "\n")
        print(f"MECP {args.system} {args.xc}: gap={gap:+.3e} Eh, ||G_seam||={pnorm:.3e} Eh/A", flush=True)
        return

    spec = SPECS[args.system]
    q0 = np.array(spec["start"], dtype=float)
    q0[3:] = np.deg2rad(q0[3:])
    bounds = np.array(spec["bounds"], dtype=float)
    bounds[3:] = np.deg2rad(bounds[3:])
    scale = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 9.0])
    sbounds = (bounds - q0[:, None]) / scale[:, None]
    cache = {"s": None, "states": None, "energies": None, "grads": None, "jac": None}

    def sample(s):
        if cache["s"] is None or not np.array_equal(cache["s"], s):
            q = q0 + scale * s
            xyz, jac = internal_to_cartesian(args.system, q)
            states, energies, grads = evaluate_pair(args.system, xyz, args.xc, previous=cache["states"])
            cache.update(s=s.copy(), states=states, energies=energies, grads=grads, jac=jac)
            gap, pnorm, _ = seam_diagnostics(energies, grads)
            print(f"{args.system} {args.xc}: Ebar={energies.mean():.10f} gap={gap:+.3e} ||G_seam||={pnorm:.3e}", flush=True)

    def mean_energy(s):
        sample(s)
        return float(cache["energies"].mean()), scale * (cache["grads"].mean(axis=0) @ cache["jac"])

    def gap_fun(s):
        sample(s)
        return float(cache["energies"][0] - cache["energies"][1])

    def gap_jac(s):
        sample(s)
        return scale * ((cache["grads"][0] - cache["grads"][1]) @ cache["jac"])

    res = minimize(
        mean_energy, np.zeros(6), method="SLSQP", jac=True, bounds=sbounds,
        constraints=[dict(type="eq", fun=gap_fun, jac=gap_jac)],
        options=dict(ftol=1e-11, maxiter=args.maxiter),
    )
    sample(res.x)
    q_opt = q0 + scale * res.x
    xyz_opt, _ = internal_to_cartesian(args.system, q_opt)
    gap, pnorm, lam = seam_diagnostics(cache["energies"], cache["grads"])
    data = dict(
        system=args.system, xc=args.xc, basis=BASIS, grid_level=GRID_LEVEL,
        nest_version=nest.__version__, pyscf_version=pyscf.__version__,
        geometry_A=xyz_opt.tolist(), energies_Eh=cache["energies"].tolist(),
        gap_Eh=gap, projected_gradient_Eh_A=pnorm, lagrange_multiplier=lam,
        accepted=bool(abs(gap) < 1e-7 and pnorm < 1e-4),
        optimizer_message=str(res.message), elapsed_seconds=perf_counter() - t0,
    )
    out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()

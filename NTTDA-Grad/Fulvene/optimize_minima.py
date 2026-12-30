"""Optimize or verify Fulvene S0 and S1 minima (Table 7) with public NEST."""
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
from pyscf.scf.addons import project_dm_nr2nr
from scipy.optimize import linear_sum_assignment, minimize

HERE = Path(__file__).resolve().parent
FUNCTIONALS = ("PBE", "TPSS", "B3LYP", "BHANDHLYP", "CAM-B3LYP", "M06-2X")
BASIS = "def2-SVP"
GTOL = 5e-4
SCF_ETOL = 1e-10
SCF_DIIS_GTOL = 1e-7
SCF_GTOL = 1e-6


def read_xyz(path):
    lines = [ln.split() for ln in path.read_text().splitlines()[2:] if ln.strip()]
    return [row[0] for row in lines], np.array([row[1:4] for row in lines], dtype=float)


def write_xyz(path, symbols, coords_bohr, comment):
    lines = [str(len(symbols)), comment]
    for s, (x, y, z) in zip(symbols, coords_bohr * BOHR):
        lines.append(f"{s:<2s} {x:15.10f} {y:15.10f} {z:15.10f}")
    path.write_text("\n".join(lines) + "\n")


def tight_diis(mf, dm0, shift, fixed_seed=None):
    """Converge SAOSCF with level shift, optionally tracking a seed's occupied subspace."""
    delta_e = np.inf

    def converged(env):
        nonlocal delta_e
        delta_e = abs(env["e_tot"] - env["last_hf_e"])
        limit = SCF_GTOL if mf.cycles and fixed_seed is None else SCF_DIIS_GTOL
        return delta_e < SCF_ETOL and env["norm_gorb"] <= limit

    with patch.multiple(
        mf, conv_tol=SCF_ETOL, conv_tol_grad=SCF_DIIS_GTOL, max_cycle=250,
        diis_space=16, chkfile=None, small_rho_cutoff=0, damp=0.0,
        level_shift=shift, check_convergence=converged, conv_check=fixed_seed is None,
    ):
        if fixed_seed is None:
            mf.kernel(dm0=dm0)
        else:
            seed_occ = fixed_seed.mo_occ
            occupied = seed_occ > 0
            proj = fixed_seed.mo_coeff[:, occupied].T @ mf.get_ovlp()

            def fixed_occ(mo_energy, mo_coeff):
                overlaps = np.abs(proj @ mo_coeff) ** 2
                rows, cols = linear_sum_assignment(overlaps, maximize=True)
                occ = np.zeros_like(mo_energy)
                occ[cols] = seed_occ[occupied][rows]
                return occ

            with patch.object(mf, "get_occ", fixed_occ):
                mf.kernel(dm0=dm0)

        coeff, occ = mf.mo_coeff, mf.mo_occ
        fock = mf.get_fock(dm=mf.make_rdm1(coeff, occ), level_shift_factor=0)
        norm = float(np.linalg.norm(mf.get_grad(coeff, occ, fock)))
        mf.converged = bool(norm <= SCF_GTOL and delta_e < SCF_ETOL)
        if mf.converged:
            mf.mo_energy, mf.mo_coeff = mf.canonicalize(coeff, occ, fock)
    return mf.converged


def converge_saoscf(mol, xc, grid_level, previous_mf=None, state=1):
    mf = mol.ROKS(xc=xc).average_occ().set(
        conv_tol=1e-10, conv_tol_grad=1e-8, max_cycle=400, damp=0.5, chkfile=None, small_rho_cutoff=0,
    )
    mf.grids.level = grid_level
    dm0 = None if previous_mf is None else project_dm_nr2nr(previous_mf.mol, previous_mf.make_rdm1(), mol)
    if xc not in ("PBE", "TPSS"):
        mf.kernel(dm0=dm0)
        if not mf.converged:
            mf.set(level_shift=0.25, damp=0.3).kernel(dm0=dm0)
            if mf.converged:
                mf.set(level_shift=0.0, damp=0.0).kernel(dm0=mf.make_rdm1())
        if not mf.converged:
            raise RuntimeError(f"{xc} SAOSCF did not converge")
        return mf

    # Pure functionals: use Tight DIIS with B3LYP fixed-occupation fallback against Aufbau flips.
    if dm0 is not None and tight_diis(mf, dm0, 0.3):
        return mf
    if dm0 is None and state == 2 and tight_diis(mf, None, 0.3):
        return mf
    seed = mol.ROKS(xc="B3LYP").average_occ().set(small_rho_cutoff=0)
    seed.grids.level = grid_level
    if not tight_diis(seed, None, 0.2):
        if not tight_diis(seed, seed.make_rdm1(), 0.2, fixed_seed=seed):
            raise RuntimeError("B3LYP seed SAOSCF did not converge")
    seed_dm = seed.make_rdm1()
    for shift, fixed in ((0.3, None), (0.3, seed), (0.5, seed)):
        if tight_diis(mf, seed_dm, shift, fixed_seed=fixed):
            return mf
    raise RuntimeError(f"{xc} SAOSCF did not converge")


def evaluate(symbols, coords_bohr, xc, grid_level, state, previous_mf=None, with_gradient=True):
    mol = gto.M(
        atom=list(zip(symbols, coords_bohr)), unit="Bohr", charge=0, spin=2,
        basis=BASIS, symmetry=False, verbose=0, max_memory=16000,
    )
    mf = converge_saoscf(mol, xc, grid_level, previous_mf=previous_mf, state=state)
    td = mf.NTTDA().set(deltaS=-1, nobeta=False, nstates=5, conv_tol=1e-7, lindep=1e-20, max_cycle=240)
    td.kernel()
    if not np.all(td.converged[:2]):
        raise RuntimeError(f"{xc} NT-TDA failed to converge S0/S1: {td.converged}")
    energies = (float(mf.e_tot + td.e[0]), float(mf.e_tot + td.e[1]))
    grad = None
    if with_gradient:
        drv = td.Gradients().set(fixed_grid=True, cphf_conv_tol=1e-9, cphf_max_cycle=160)
        grad = np.asarray(drv.kernel(state=state), dtype=float)
    return mf, energies, grad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xc", choices=FUNCTIONALS, required=True)
    parser.add_argument("--state", choices=("s0", "s1"), required=True)
    parser.add_argument("--grid", type=int, default=5, help="Optimization grid (pure functionals use 3 then SP at 5)")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    lib.num_threads(args.threads)

    state_idx = 1 if args.state == "s0" else 2
    src = args.input or HERE / "geometry/reference_mscaspt2/fc.xyz"
    symbols, coords_a = read_xyz(src)
    x = (coords_a / BOHR).ravel()

    out = args.output or HERE / "results" / f"fulvene_{args.xc.lower()}_{args.state}{'_check' if args.check_only else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()

    if args.check_only:
        _, (e0, e1), grad = evaluate(symbols, x.reshape(-1, 3), args.xc, args.grid, state_idx, with_gradient=True)
        gmax = float(np.max(np.abs(grad)))
        data = dict(
            xc=args.xc, state=args.state, basis=BASIS, grid_level=args.grid,
            nest_version=nest.__version__, pyscf_version=pyscf.__version__,
            energies_Eh=dict(S0=e0, S1=e1), gradient_max_Eh_bohr=gmax,
            check_only=True, elapsed_seconds=perf_counter() - t0,
        )
        out.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Fulvene {args.xc} {args.state} (grid {args.grid}): S0={e0:.10f}, S1={e1:.10f}, max|g|={gmax:.3e}", flush=True)
        return

    opt_grid = 3 if args.xc in ("PBE", "TPSS") else args.grid
    cache = {"mf": None, "pos": None, "e": None, "g": None}
    ckpt = out.with_suffix(".checkpoint.xyz")

    def objective(y):
        if cache["pos"] is None or not np.array_equal(cache["pos"], y):
            mf, energies, grad = evaluate(symbols, y.reshape(-1, 3), args.xc, opt_grid, state_idx, cache["mf"], True)
            cache.update(mf=mf, pos=y.copy(), e=energies[state_idx - 1], g=grad.ravel())
        return cache["e"], cache["g"]

    def callback(y):
        write_xyz(ckpt, symbols, y.reshape(-1, 3), f"Fulvene {args.xc} {args.state} checkpoint")
        val, g = objective(y)
        print(f"{args.xc} {args.state} E={val:.10f} Eh max|g|={np.max(np.abs(g)):.3e}", flush=True)

    res = minimize(objective, x, method="L-BFGS-B", jac=True, callback=callback,
                   options=dict(gtol=GTOL, ftol=0.0, maxiter=120))
    _, g_final = objective(res.x)
    gmax = float(np.max(np.abs(g_final)))
    accepted = bool(gmax <= GTOL)
    # Final energy evaluation on level-5 grid for Table 7 consistency.
    _, (e0, e1), _ = evaluate(symbols, res.x.reshape(-1, 3), args.xc, 5, state_idx, cache["mf"], with_gradient=False)
    data = dict(
        xc=args.xc, state=args.state, basis=BASIS, opt_grid_level=opt_grid, energy_grid_level=5,
        nest_version=nest.__version__, pyscf_version=pyscf.__version__,
        accepted=accepted, energies_Eh=dict(S0=e0, S1=e1), gradient_max_Eh_bohr=gmax,
        optimizer_message=str(res.message), elapsed_seconds=perf_counter() - t0,
    )
    out.write_text(json.dumps(data, indent=2) + "\n")
    write_xyz(out.with_suffix(".xyz"), symbols, res.x.reshape(-1, 3), f"Fulvene {args.xc} {args.state} accepted={accepted}")


if __name__ == "__main__":
    main()

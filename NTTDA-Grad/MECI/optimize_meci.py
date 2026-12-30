"""Optimize or verify the seven S0/S1 conical intersections (Table 5) with public NEST."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import nest
import numpy as np
import pyscf
from pyscf import gto, lib
from pyscf.data.nist import BOHR
from pyscf.scf.addons import project_dm_nr2nr
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
BASIS = "6-31+G**"
GRID_LEVEL = 2
ALPHA = 0.02
GAP_TOL = 3.6e-4
GRAD_TOL = 5e-4
SIGMAS = (5.0, 10.0, 20.0, 40.0)
FUNCTIONALS = ("BHANDHLYP", "B3LYP", "TPSS")

STRUCTURES = {
    "ethylene_tw_pyr": 0,
    "ethylene_ethylidene": 0,
    "methyliminium_tw_bla": 1,
    "methyliminium_methylimine": 1,
    "psb3_tw_bla": 1,
    "styrene_tw_pyr1": 0,
    "styrene_tw_pyr2": 0,
}


def read_xyz(path):
    lines = [ln.split() for ln in path.read_text().splitlines()[2:] if ln.strip()]
    return [row[0] for row in lines], np.array([row[1:4] for row in lines], dtype=float)


def penalty_value_and_gradient(e0, e1, g0, g1, sigma, alpha=ALPHA):
    """Levine et al. (2008) penalty function F_sigma and its Cartesian gradient."""
    if e1 < e0:
        e0, e1, g0, g1 = e1, e0, g1, g0
    d = e1 - e0
    denom = d + alpha
    val = 0.5 * (e0 + e1) + sigma * (d * d) / denom
    df_dd = sigma * d * (d + 2.0 * alpha) / (denom * denom)
    grad = 0.5 * (g0 + g1) + df_dd * (g1 - g0)
    return float(val), grad, float(d)


def evaluate_two_singlets(symbols, coords_bohr, charge, xc, previous_mf=None):
    t0 = perf_counter()
    mol = gto.M(
        atom=list(zip(symbols, coords_bohr)), unit="Bohr", charge=charge, spin=2,
        basis=BASIS, symmetry=False, verbose=0, max_memory=8000,
    )
    mf = mol.ROKS(xc=xc).average_occ().set(
        conv_tol=1e-10, conv_tol_grad=1e-8, max_cycle=400, damp=0.5, chkfile=None, small_rho_cutoff=0,
    )
    mf.grids.level = GRID_LEVEL
    dm0 = None if previous_mf is None else project_dm_nr2nr(previous_mf.mol, previous_mf.make_rdm1(), mol)
    mf.kernel(dm0=dm0)
    if not mf.converged:
        mf.set(level_shift=0.3, damp=0.5).kernel(dm0=dm0)
        if mf.converged:
            mf.set(level_shift=0.0, damp=0.0).kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"SAOSCF failed for {xc}")
    td = mf.NTTDA().set(deltaS=-1, nobeta=False, nstates=4, conv_tol=1e-6, lindep=1e-20, max_cycle=400)
    td.kernel()
    if not np.all(td.converged[:2]):
        raise RuntimeError(f"NT-TDA failed to converge lowest 2 singlets: {td.converged}")
    drv = td.Gradients().set(fixed_grid=True, cphf_conv_tol=1e-10, cphf_max_cycle=160)
    g0 = np.asarray(drv.kernel(state=1), dtype=float)
    g1 = np.asarray(drv.kernel(state=2), dtype=float)
    e0, e1 = float(mf.e_tot + td.e[0]), float(mf.e_tot + td.e[1])
    return mf, (e0, e1), (g0, g1), perf_counter() - t0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", choices=list(STRUCTURES), required=True)
    parser.add_argument("--xc", choices=FUNCTIONALS, required=True)
    parser.add_argument("--input", type=Path, help="Starting XYZ (defaults to MRCISD reference)")
    parser.add_argument("--sigma", type=float, default=5.0, help="Initial penalty weight (or fixed sigma for --check-only)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    lib.num_threads(args.threads)

    charge = STRUCTURES[args.structure]
    src = args.input or HERE / f"geometry/reference_mrcisd/{args.structure}.xyz"
    symbols, coords_a = read_xyz(src)
    x = (coords_a / BOHR).ravel()

    out = args.output or HERE / "results" / f"meci_{args.structure}_{args.xc.lower()}{'_check' if args.check_only else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.check_only:
        _, (e0, e1), (g0, g1), dt = evaluate_two_singlets(symbols, x.reshape(-1, 3), charge, args.xc)
        val, pgrad, gap = penalty_value_and_gradient(e0, e1, g0, g1, args.sigma)
        gmax = float(np.max(np.abs(pgrad)))
        data = dict(
            structure=args.structure, xc=args.xc, basis=BASIS, grid_level=GRID_LEVEL,
            nest_version=nest.__version__, pyscf_version=pyscf.__version__,
            sigma=args.sigma, alpha=ALPHA, E0_Eh=e0, E1_Eh=e1, gap_Eh=gap,
            penalty_Eh=val, gradmax_Eh_bohr=gmax,
            accepted=bool(gap <= GAP_TOL and gmax <= GRAD_TOL),
            check_only=True, elapsed_seconds=dt,
        )
        out.write_text(json.dumps(data, indent=2) + "\n")
        print(f"MECI {args.structure} {args.xc} (sigma={args.sigma:g}): gap={gap:.3e} Eh, max|gF|={gmax:.3e} Eh/Bohr", flush=True)
        return

    sigmas = [s for s in SIGMAS if s >= args.sigma] or [args.sigma]
    cache = {"mf": None, "pos": None, "energies": None, "grads": None}
    history = []
    accepted = False
    final_info = {}

    for sigma in sigmas:
        def objective(y):
            if cache["pos"] is None or not np.array_equal(cache["pos"], y):
                mf, energies, grads, _ = evaluate_two_singlets(symbols, y.reshape(-1, 3), charge, args.xc, cache["mf"])
                cache.update(mf=mf, pos=y.copy(), energies=energies, grads=grads)
            val, pgrad, gap = penalty_value_and_gradient(*cache["energies"], *cache["grads"], sigma)
            gmax = float(np.max(np.abs(pgrad)))
            history.append(dict(sigma=sigma, E0_Eh=cache["energies"][0], E1_Eh=cache["energies"][1], gap_Eh=gap, gradmax_Eh_bohr=gmax))
            print(f"{args.structure} {args.xc} sigma={sigma:g} eval={len(history)} gap={gap:.3e} max|gF|={gmax:.3e}", flush=True)
            return val, pgrad.ravel()

        res = minimize(objective, x, method="BFGS", jac=True, options=dict(gtol=GRAD_TOL, maxiter=120, norm=np.inf))
        x = res.x.copy()
        val, pgrad = objective(x)
        gap = abs(cache["energies"][1] - cache["energies"][0])
        gmax = float(np.max(np.abs(pgrad)))
        final_info = dict(
            sigma=sigma, E0_Eh=cache["energies"][0], E1_Eh=cache["energies"][1],
            gap_Eh=gap, gradmax_Eh_bohr=gmax, optimizer_message=str(res.message),
        )
        if gmax <= GRAD_TOL and gap <= GAP_TOL:
            accepted = True
            break

    data = dict(
        structure=args.structure, xc=args.xc, basis=BASIS, grid_level=GRID_LEVEL,
        nest_version=nest.__version__, pyscf_version=pyscf.__version__,
        alpha=ALPHA, accepted=accepted, coords_A=(x.reshape(-1, 3) * BOHR).tolist(),
        history=history, **final_info,
    )
    out.write_text(json.dumps(data, indent=2) + "\n")
    if accepted:
        lines = [str(len(symbols)), f"MECI {args.structure} {args.xc} NT-TDA"]
        lines.extend(f"{s:<2s} {c[0]:15.10f} {c[1]:15.10f} {c[2]:15.10f}" for s, c in zip(symbols, data["coords_A"]))
        out.with_suffix(".xyz").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

"""Optimize or verify Fulvene free and planar-constrained S0/S1 CIs (Table 6) with public NEST."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import nest
import numpy as np
import pyscf
from pyscf import gto, lib
from pyscf.data.nist import BOHR
from scipy.optimize import minimize

from optimize_minima import BASIS, FUNCTIONALS, converge_saoscf, read_xyz, write_xyz

HERE = Path(__file__).resolve().parent
SIGMAS = (10.0, 30.0, 100.0, 300.0)
ALPHA = 0.02
GAP_TOL = 1e-4
GRAD_TOL = 5e-4


def torsion_rad(coords_bohr):
    """Exocyclic dihedral C2-C1-C6-H8 (0-based indices 1, 0, 5, 7)."""
    p = np.asarray(coords_bohr).reshape(-1, 3)[[1, 0, 5, 7]]
    b0, b1, b2 = p[0] - p[1], p[2] - p[1], p[3] - p[2]
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def constraint(x):
    d = torsion_rad(x) - np.pi
    return float(np.arctan2(np.sin(d), np.cos(d)))


def constraint_jac(x):
    x = np.asarray(x, dtype=float).ravel()
    h = 1e-5
    g = np.zeros_like(x)
    for i in range(x.size):
        d = np.zeros_like(x)
        d[i] = h
        a = constraint(x + d) - constraint(x - d)
        g[i] = np.arctan2(np.sin(a), np.cos(a)) / (2.0 * h)
    return g


def project_gradient(x, grad, constrained):
    g = np.asarray(grad, dtype=float).ravel().copy()
    if constrained:
        j = constraint_jac(x)
        g -= j * (np.dot(j, g) / np.dot(j, j))
    return g


def penalty_value_and_gradient(e0, e1, g0, g1, sigma):
    if e1 < e0:
        e0, e1, g0, g1 = e1, e0, g1, g0
    d = e1 - e0
    denom = d + ALPHA
    val = 0.5 * (e0 + e1) + sigma * (d * d) / denom
    df_dd = sigma * d * (d + 2.0 * ALPHA) / (denom * denom)
    return float(val), 0.5 * (g0 + g1) + df_dd * (g1 - g0), float(d)


def evaluate_pair(symbols, coords_bohr, xc, grid_level, previous_mf=None):
    mol = gto.M(
        atom=list(zip(symbols, coords_bohr)), unit="Bohr", charge=0, spin=2,
        basis=BASIS, symmetry=False, verbose=0, max_memory=16000,
    )
    mf = converge_saoscf(mol, xc, grid_level, previous_mf=previous_mf, state=1)
    td = mf.NTTDA().set(deltaS=-1, nobeta=False, nstates=5, conv_tol=1e-7, lindep=1e-20, max_cycle=240)
    td.kernel()
    if not np.all(td.converged[:2]):
        raise RuntimeError(f"{xc} NT-TDA failed to converge S0/S1: {td.converged}")
    drv = td.Gradients().set(fixed_grid=True, cphf_conv_tol=1e-9, cphf_max_cycle=160)
    g0 = np.asarray(drv.kernel(state=1), dtype=float).ravel()
    g1 = np.asarray(drv.kernel(state=2), dtype=float).ravel()
    return mf, (float(mf.e_tot + td.e[0]), float(mf.e_tot + td.e[1])), (g0, g1)


class _Stationary(Exception):
    def __init__(self, coords):
        self.coords = coords.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xc", choices=FUNCTIONALS, required=True)
    parser.add_argument("--kind", choices=("ci_free", "ci_torsion"), required=True)
    parser.add_argument("--sigma", type=float, default=10.0)
    parser.add_argument("--grid", type=int, default=5)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    lib.num_threads(args.threads)

    constrained = args.kind == "ci_torsion"
    default_in = HERE / "geometry/reference_mscaspt2" / ("ci_planar.xyz" if constrained else "ci_free.xyz")
    src = args.input or default_in
    symbols, coords_a = read_xyz(src)
    x = (coords_a / BOHR).ravel()

    out = args.output or HERE / "results" / f"fulvene_{args.xc.lower()}_{args.kind}{'_check' if args.check_only else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()

    if args.check_only:
        _, (e0, e1), (g0, g1) = evaluate_pair(symbols, x.reshape(-1, 3), args.xc, args.grid)
        _, pgrad, gap = penalty_value_and_gradient(e0, e1, g0, g1, args.sigma)
        gmax = float(np.max(np.abs(project_gradient(x, pgrad, constrained))))
        tor_err = abs(constraint(x))
        data = dict(
            xc=args.xc, kind=args.kind, basis=BASIS, grid_level=args.grid, sigma=args.sigma,
            nest_version=nest.__version__, pyscf_version=pyscf.__version__,
            E0_Eh=e0, E1_Eh=e1, gap_Eh=gap, allowed_gradmax_Eh_bohr=gmax,
            torsion_deg=float(np.rad2deg(abs(torsion_rad(x)))), torsion_error_rad=tor_err,
            accepted=bool(gap <= GAP_TOL and gmax <= GRAD_TOL and (not constrained or tor_err <= 1e-6)),
            check_only=True, elapsed_seconds=perf_counter() - t0,
        )
        out.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Fulvene {args.xc} {args.kind} (sigma={args.sigma:g}): gap={gap:.3e} Eh, max|g|={gmax:.3e}", flush=True)
        return

    constraints = [dict(type="eq", fun=constraint, jac=constraint_jac)] if constrained else []
    sigmas = [s for s in SIGMAS if s >= args.sigma] or [args.sigma]
    cache = {"mf": None, "pos": None, "e": None, "g": None}
    accepted = False
    last_state = {}

    for sigma in sigmas:
        def sample(y):
            if cache["pos"] is None or not np.array_equal(cache["pos"], y):
                mf, energies, grads = evaluate_pair(symbols, y.reshape(-1, 3), args.xc, args.grid, cache["mf"])
                cache.update(mf=mf, pos=y.copy(), e=energies, g=grads)
            val, pgrad, gap = penalty_value_and_gradient(*cache["e"], *cache["g"], sigma)
            gmax = float(np.max(np.abs(project_gradient(y, pgrad, constrained))))
            tor_err = abs(constraint(y))
            st = dict(
                sigma=sigma, E0_Eh=cache["e"][0], E1_Eh=cache["e"][1], gap_Eh=gap,
                allowed_gradmax_Eh_bohr=gmax, torsion_error_rad=tor_err,
                stationary=bool(gmax <= GRAD_TOL and (not constrained or tor_err <= 1e-6)),
            )
            return val, pgrad, st

        def objective(y):
            val, pgrad, _ = sample(y)
            return val, pgrad

        def callback(y):
            nonlocal last_state
            _, _, last_state = sample(y)
            print(f"{args.xc} {args.kind} sigma={sigma:g} gap={last_state['gap_Eh']:.3e} gmax={last_state['allowed_gradmax_Eh_bohr']:.3e}", flush=True)
            if last_state["stationary"]:
                raise _Stationary(y)

        try:
            if constrained:
                res = minimize(objective, x, method="SLSQP", jac=True, constraints=constraints,
                               callback=callback, options=dict(maxiter=120, ftol=1e-11))
            else:
                res = minimize(objective, x, method="L-BFGS-B", jac=True, callback=callback,
                               options=dict(maxiter=120, ftol=1e-11, gtol=GRAD_TOL))
            x = res.x.copy()
        except _Stationary as stop:
            x = stop.coords.copy()
        _, _, last_state = sample(x)
        if last_state["stationary"] and last_state["gap_Eh"] < GAP_TOL:
            accepted = True
            break

    data = dict(
        xc=args.xc, kind=args.kind, basis=BASIS, grid_level=args.grid,
        nest_version=nest.__version__, pyscf_version=pyscf.__version__,
        accepted=accepted, elapsed_seconds=perf_counter() - t0, **last_state,
    )
    out.write_text(json.dumps(data, indent=2) + "\n")
    write_xyz(out.with_suffix(".xyz"), symbols, x.reshape(-1, 3), f"Fulvene {args.xc} {args.kind} accepted={accepted}")


if __name__ == "__main__":
    main()

"""Optimize or verify the 12 Franck-Condon S0 minima for Table 5 with public NEST."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import nest
import numpy as np
import pyscf
from pyscf import dft, gto, lib
from pyscf.data.nist import BOHR
from scipy.optimize import linear_sum_assignment, minimize

HERE = Path(__file__).resolve().parent
MOLECULES = ("ethylene", "methyliminium", "PSB3", "styrene")
FUNCTIONALS = ("BHANDHLYP", "B3LYP", "TPSS")
BASIS = "6-31+G**"
GRID_LEVEL = 2
GRAD_LIMIT = 2e-5


def initial_geometry(name):
    """Return (symbols, coords_angstrom, charge) for starting FC structures."""
    if name in ("ethylene", "methyliminium"):
        syms = list("CCHHHH" if name == "ethylene" else "CNHHHH")
        coords = np.array([
            [0.0, 0.0, 0.0], [1.32, 0.0, 0.0], [-0.54, 0.93, 0.0],
            [-0.54, -0.93, 0.0], [1.86, 0.93, 0.0], [1.86, -0.93, 0.0],
        ])
        return syms, coords, int(name == "methyliminium")
    if name == "PSB3":
        c = np.array([[1.20 * i, 0.69 * (i % 2), 0.0] for i in range(6)])
        h = [p + [0.0, 1.07 * (-1) ** (i + 1), 0.0] for i, p in enumerate(c)]
        coords = np.vstack([c, h, [-0.93, 0.535, 0.0], c[-1] + [0.90, -0.52, 0.0]])
        return list("CCCCCNHHHHHHHH"), coords, 1
    ring = np.arange(6) * np.pi / 3.0
    u = np.column_stack([np.cos(ring), np.sin(ring), np.zeros(6)])
    coords = np.vstack([
        1.395 * u, [2.865, 0.0, 0.0], [3.535, 1.16, 0.0],
        2.48 * u[1:], [3.405, -0.935, 0.0], [3.0, 2.095, 0.0], [4.615, 1.16, 0.0],
    ])
    return list("CCCCCCCCHHHHHHHH"), coords, 0


def read_xyz(path):
    lines = [ln.split() for ln in path.read_text().splitlines()[2:] if ln.strip()]
    return [row[0] for row in lines], np.array([row[1:4] for row in lines], dtype=float)


def build_saoscf(mol, xc, prev_coeff=None, prev_occ=None):
    mf = mol.ROKS(xc=xc).average_occ().set(
        conv_tol=1e-11, conv_tol_grad=1e-8, max_cycle=220, chkfile=None, small_rho_cutoff=0,
    )
    mf.grids.level = GRID_LEVEL
    coeff, occ = prev_coeff, prev_occ
    if coeff is None and xc in ("B3LYP", "TPSS") and mol.natm == 6 and mol.atom_symbol(1) == "N":
        # Methyliminium: seed the triplet SAOSCF from the closed-shell frontier pair.
        closed = mol.copy()
        closed.spin = 0
        seed = dft.RKS(closed).set(xc=xc, conv_tol=1e-11, chkfile=None)
        seed.grids.level = GRID_LEVEL
        seed.kernel()
        if not seed.converged:
            raise RuntimeError("Closed-shell frontier seed failed")
        coeff, occ = seed.mo_coeff, seed.mo_occ.copy()
        n_half = mol.nelectron // 2
        occ[n_half - 1:n_half + 1] = 1.0
    dm0 = None
    if coeff is not None:
        dm0 = (coeff * occ) @ coeff.T
        proj = coeff[:, occ > 0].T @ mf.get_ovlp()

        def occupations(energy, c):
            rows, cols = linear_sum_assignment(-(np.abs(proj @ c) ** 2))
            w = np.zeros_like(energy)
            w[cols] = occ[occ > 0][rows]
            return w

        mf.get_occ = occupations
        mf.diis_space = 14
    mf.kernel(dm0=dm0)
    if not mf.converged:
        mf.set(level_shift=0.25, damp=0.3).kernel(dm0=dm0)
        if mf.converged:
            mf.set(level_shift=0.0, damp=0.0).kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"SAOSCF failed for {xc}")
    return mf


def evaluate(symbols, coords_bohr, charge, xc, prev_coeff=None, prev_occ=None):
    t0 = perf_counter()
    mol = gto.M(
        atom=list(zip(symbols, coords_bohr)), unit="Bohr", charge=charge, spin=2,
        basis=BASIS, symmetry=False, verbose=0, max_memory=4000,
    )
    mf = build_saoscf(mol, xc, prev_coeff, prev_occ)
    td = mf.NTTDA().set(deltaS=-1, nobeta=False, nstates=2, conv_tol=1e-8, lindep=1e-20, max_cycle=180)
    td.kernel()
    if not td.converged[0]:
        raise RuntimeError(f"NT-TDA S0 root failed to converge for {xc}")
    grad = np.asarray(td.Gradients().set(fixed_grid=True, cphf_conv_tol=1e-10).kernel(state=1), dtype=float)
    energy = float(mf.e_tot + td.e[0])
    return mf, energy, grad, perf_counter() - t0


def preconditioner(y):
    h = 0.008 * np.eye(y.size)
    x = y.reshape(-1, 3)
    for i, ri in enumerate(x):
        for j, rj in enumerate(x[:i]):
            r = np.linalg.norm(ri - rj)
            k = 0.40 if r * BOHR < 1.7 else (0.066 if r * BOHR < 2.65 else 0.003)
            a = np.zeros_like(x)
            a[i], a[j] = (ri - rj) / r, (rj - ri) / r
            h += k * np.outer(a, a)
    return np.linalg.inv(np.linalg.cholesky(h).T)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--molecule", choices=MOLECULES, required=True)
    parser.add_argument("--xc", choices=FUNCTIONALS, required=True)
    parser.add_argument("--input", type=Path, help="Optional starting XYZ (Angstrom)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    lib.num_threads(args.threads)

    symbols, coords_a, charge = initial_geometry(args.molecule)
    if args.input is not None:
        symbols, coords_a = read_xyz(args.input)
    y0 = (coords_a / BOHR).ravel()

    out = args.output or HERE / "results" / f"fc_{args.molecule}_{args.xc}{'_check' if args.check_only else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.check_only:
        _, energy, grad, dt = evaluate(symbols, y0.reshape(-1, 3), charge, args.xc)
        data = dict(
            molecule=args.molecule, xc=args.xc, basis=BASIS, grid_level=GRID_LEVEL,
            nest_version=nest.__version__, pyscf_version=pyscf.__version__,
            energy_Eh=energy, gradient_max_Eh_bohr=float(np.max(np.abs(grad))),
            coords_A=coords_a.tolist(), check_only=True, elapsed_seconds=dt,
        )
        out.write_text(json.dumps(data, indent=2) + "\n")
        print(f"FC {args.molecule} {args.xc}: E={energy:.10f} Eh, max|g|={data['gradient_max_Eh_bohr']:.3e}", flush=True)
        return

    pre = preconditioner(y0)
    state = {"coeff": None, "occ": None, "last": None}
    history = []

    def objective(z):
        y = y0 + pre @ z
        mf, e, g, dt = evaluate(symbols, y.reshape(-1, 3), charge, args.xc, state["coeff"], state["occ"])
        state["coeff"], state["occ"] = mf.mo_coeff, mf.mo_occ
        gmax = float(np.max(np.abs(g)))
        history.append(dict(energy_Eh=e, gradient_max_Eh_bohr=gmax, elapsed_seconds=dt))
        state["last"] = (y.copy(), e, g.copy())
        print(f"FC {args.molecule} {args.xc} eval {len(history)}: E={e:.10f} Eh max|g|={gmax:.3e}", flush=True)
        return e, pre.T @ g.ravel()

    res = minimize(objective, np.zeros_like(y0), method="BFGS", jac=True, options=dict(gtol=1e-7, maxiter=120))
    y_opt, e_opt, g_opt = state["last"]
    gmax = float(np.max(np.abs(g_opt)))
    data = dict(
        molecule=args.molecule, xc=args.xc, basis=BASIS, grid_level=GRID_LEVEL,
        nest_version=nest.__version__, pyscf_version=pyscf.__version__,
        accepted=bool(gmax <= GRAD_LIMIT), energy_Eh=e_opt, gradient_max_Eh_bohr=gmax,
        coords_A=(y_opt.reshape(-1, 3) * BOHR).tolist(), optimizer_message=str(res.message),
        history=history,
    )
    out.write_text(json.dumps(data, indent=2) + "\n")
    if data["accepted"]:
        lines = [str(len(symbols)), f"FC {args.molecule} {args.xc} NT-TDA S0 minimum"]
        lines.extend(f"{s:<2s} {x:15.10f} {y:15.10f} {z:15.10f}" for s, (x, y, z) in zip(symbols, data["coords_A"]))
        out.with_suffix(".xyz").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

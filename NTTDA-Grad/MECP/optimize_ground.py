"""Optimize or verify CH2O (S0) and CH2O+ (D0) ground-state references (Tables 8-9) with public NEST."""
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

HERE = Path(__file__).resolve().parent
FUNCTIONALS = ("PBE", "TPSS", "B3LYP", "PBE0", "BHANDHLYP", "CAM-B3LYP")
SYSTEMS = ("CH2O", "CH2O+")
BASIS = "cc-pVTZ"
GRID_LEVEL = 4
SYMBOLS = ("C", "O", "H", "H")
INITIAL_A = np.array([
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 1.2],
    [0.95, 0.0, -0.57],
    [-0.95, 0.0, -0.57],
])


def read_xyz(path):
    lines = [ln.split() for ln in path.read_text().splitlines()[2:] if ln.strip()]
    return [r[0] for r in lines], np.array([r[1:4] for r in lines], dtype=float)


def evaluate(system, coords_bohr, xc, previous_mf=None):
    charge = 1 if system == "CH2O+" else 0
    spin = 1 if system == "CH2O+" else 2
    channel = 0 if system == "CH2O+" else -1
    mol = gto.M(
        atom=list(zip(SYMBOLS, coords_bohr)), unit="Bohr", charge=charge, spin=spin,
        basis=BASIS, symmetry=False, verbose=0, max_memory=4000,
    )
    mf = mol.ROKS(xc=xc).average_occ().set(
        conv_tol=1e-11, conv_tol_grad=1e-8, max_cycle=220, chkfile=None, small_rho_cutoff=0,
    )
    mf.grids.level = GRID_LEVEL
    dm0 = None if previous_mf is None else previous_mf.make_rdm1()
    mf.kernel(dm0=dm0)
    if not mf.converged:
        mf.set(level_shift=0.25, damp=0.3).kernel(dm0=dm0)
        if mf.converged:
            mf.set(level_shift=0.0, damp=0.0).kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"{system} {xc} SAOSCF did not converge")
    td = mf.NTTDA().set(deltaS=channel, nobeta=False, nstates=2, conv_tol=1e-8, lindep=1e-20, max_cycle=180)
    td.kernel()
    if not td.converged[0]:
        raise RuntimeError(f"{system} {xc} NT-TDA did not converge")
    drv = td.Gradients().set(fixed_grid=True, cphf_conv_tol=1e-10, cphf_max_cycle=180)
    grad = np.asarray(drv.kernel(state=1), dtype=float)
    energy = float(mf.e_tot + td.e[0])
    return mf, energy, grad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--xc", choices=FUNCTIONALS, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    lib.num_threads(args.threads)

    coords_a = INITIAL_A if args.input is None else read_xyz(args.input)[1]
    y0 = (coords_a / BOHR).ravel()
    tag = "CH2Oplus" if args.system == "CH2O+" else "CH2O"
    out = args.output or HERE / "results" / f"ground_{tag}_{args.xc}{'_check' if args.check_only else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()

    if args.check_only:
        _, energy, grad = evaluate(args.system, y0.reshape(-1, 3), args.xc)
        gmax = float(np.max(np.abs(grad)))
        data = dict(
            system=args.system, xc=args.xc, basis=BASIS, grid_level=GRID_LEVEL,
            nest_version=nest.__version__, pyscf_version=pyscf.__version__,
            energy_Eh=energy, gradient_max_Eh_bohr=gmax, check_only=True,
            elapsed_seconds=perf_counter() - t0,
        )
        out.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Ground {args.system} {args.xc}: E={energy:.10f} Eh, max|g|={gmax:.3e}", flush=True)
        return

    cache = {"mf": None, "last": None}

    def objective(y):
        mf, e, g = evaluate(args.system, y.reshape(-1, 3), args.xc, cache["mf"])
        cache["mf"] = mf
        cache["last"] = (y.copy(), e, g.copy())
        print(f"{args.system} {args.xc}: E={e:.10f} Eh max|g|={np.max(np.abs(g)):.3e}", flush=True)
        return e, g.ravel()

    res = minimize(objective, y0, method="BFGS", jac=True, options=dict(gtol=2e-5, maxiter=120))
    y_opt, e_opt, g_opt = cache["last"]
    gmax = float(np.max(np.abs(g_opt)))
    data = dict(
        system=args.system, xc=args.xc, basis=BASIS, grid_level=GRID_LEVEL,
        nest_version=nest.__version__, pyscf_version=pyscf.__version__,
        accepted=bool(res.success and gmax <= 2e-5), energy_Eh=e_opt, gradient_max_Eh_bohr=gmax,
        coords_A=(y_opt.reshape(-1, 3) * BOHR).tolist(), optimizer_message=str(res.message),
        elapsed_seconds=perf_counter() - t0,
    )
    out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Optimize or verify a planar C2h butadiene singlet with public NEST."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import nest
import numpy as np
import pyscf
from pyscf import gto, lib, symm
from pyscf.data.nist import BOHR, HARTREE2EV
from pyscf.scf import hf_symm
from pyscf.scf.addons import project_dm_nr2nr
from scipy.optimize import minimize

from analyze import FUNCTIONALS, STATES, bond_metrics, read_xyz

HERE = Path(__file__).resolve().parent
PAIRS = ((0, 3), (1, 2), (4, 8), (5, 9), (6, 7))
BASIS = "6-311G**"
GRID_LEVEL = 2


def root_labels(td):
    """Assign state irreps using the excitation irrep times the reference irrep."""
    mf = td._scf
    group = mf.mol.groupname
    orbitals = hf_symm.get_orbsym(mf.mol, mf.mo_coeff)
    occ = mf.mo_occ
    closed, open_, virtual = (orbitals[occ == n] for n in (2, 1, 0))
    ref = hf_symm.get_wfnsym(mf, mf.mo_coeff, occ, orbitals)
    excitations = symm.direct_prod(np.r_[closed, open_], np.r_[open_, virtual], group)
    ids = symm.direct_prod(excitations.ravel(), np.array([ref]), group).reshape(excitations.shape)
    labels = []
    for i, (x, _) in enumerate(td.xy):
        weight = abs(x)**2
        fractions = {symm.irrep_id2name(group, int(k)): float(weight[ids == k].sum() / weight.sum())
                     for k in np.unique(ids)}
        label = max(fractions, key=fractions.get)
        labels.append(dict(root=i + 1, symmetry=label if fractions[label] > 0.999 else "mixed",
                           weights=fractions, excitation_Eh=float(td.e[i]),
                           excitation_eV=float(td.e[i] * HARTREE2EV)))
    return labels


def evaluate(symbols, coords, xc, state, previous=None):
    start = perf_counter()
    mol = gto.M(atom=list(zip(symbols, coords)), unit="Bohr", spin=2, basis=BASIS,
                symmetry="C2h", verbose=0, max_memory=800)
    mf = mol.ROKS(xc=xc).average_occ().set(conv_tol=1e-11, conv_tol_grad=1e-8, max_cycle=180,
                                         chkfile=None, small_rho_cutoff=0, direct_scf_tol=1e-12)
    mf.grids.level = GRID_LEVEL
    dm = None if previous is None else project_dm_nr2nr(previous.mol, previous.make_rdm1(), mol)
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError("Butadiene SAOSCF did not converge")
    td = mf.NTTDA().set(deltaS=-1, nobeta=False, nstates=8, conv_tol=1e-8,
                        lindep=1e-20, max_cycle=180)
    td.kernel()
    if len(td.e) != 8 or not np.all(td.converged):
        raise RuntimeError(f"Eight NT-TDA roots did not converge: {td.converged}")
    labels = root_labels(td)
    ag = [row for row in labels if row["symmetry"] == "Ag"]
    ordinal = STATES.index(state)
    if len(ag) <= ordinal:
        raise RuntimeError(f"Cannot identify {state}: {labels}")
    root = ag[ordinal]["root"]
    driver = td.Gradients().set(fixed_grid=True, cphf_conv_tol=1e-12, cphf_max_cycle=160)
    gradient = driver.kernel(state=root)
    if not np.isfinite(gradient).all():
        raise RuntimeError("Nonfinite NT-TDA gradient")
    bonds, bla = bond_metrics(coords * BOHR)
    row = dict(nest_version=nest.__version__, pyscf_version=pyscf.__version__, state=state, xc=xc,
               basis=BASIS, grid_level=GRID_LEVEL, symmetry=mol.groupname, selected_root=root,
               root_symmetries=labels, reference_energy_Eh=float(mf.e_tot),
               energy_Eh=float(mf.e_tot + td.e[root - 1]), bonds_A=bonds, bla_A=bla,
               coords_A=(coords * BOHR).tolist(), gradient_Eh_bohr=gradient.tolist(),
               gradient_max_Eh_bohr=float(np.max(abs(gradient))),
               elapsed_seconds=perf_counter() - start)
    return row, mf


def optimize(symbols, coords, xc, state, output):
    initial = np.array([(coords[a, :2] - coords[b, :2]) / 2 for a, b in PAIRS]).ravel()
    history = []
    previous = None

    def objective(q):
        nonlocal previous
        full = np.zeros_like(coords)
        for pair, (a, b) in zip(q.reshape(-1, 2), PAIRS):
            full[a, :2], full[b, :2] = pair, -pair
        row, previous = evaluate(symbols, full, xc, state, previous)
        g = np.asarray(row["gradient_Eh_bohr"])
        reduced = np.array([g[a, :2] - g[b, :2] for a, b in PAIRS]).ravel()
        history.append(dict(energy_Eh=row["energy_Eh"], coords_A=row["coords_A"],
                            gradient_max_Eh_bohr=row["gradient_max_Eh_bohr"]))
        print(f"{state} {xc} evaluation {len(history)}: root {row['selected_root']}, "
              f"max|g|={row['gradient_max_Eh_bohr']:.3e} Eh/Bohr", flush=True)
        objective.endpoint = row
        objective.last_q = q.copy()
        return row["energy_Eh"], reduced

    result = minimize(objective, initial, jac=True, method="BFGS",
                      options=dict(gtol=1.9e-4, maxiter=100, norm=np.inf))
    if not np.array_equal(result.x, objective.last_q):
        objective(result.x)
    row = objective.endpoint
    row["optimization"] = dict(success=bool(result.success), message=str(result.message),
                               iterations=int(result.nit), history=history)
    if result.success:
        xyz = [str(len(symbols)), f"{state} {xc.upper()} NT-TDA optimized"]
        xyz.extend(f"{atom} {x:.9f} {y:.9f} {z:.9f}"
                   for atom, (x, y, z) in zip(symbols, row["coords_A"]))
        output.with_suffix(".xyz").write_text("\n".join(xyz) + "\n")
    return row, bool(result.success)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", choices=STATES, required=True)
    parser.add_argument("--xc", choices=FUNCTIONALS, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, help="JSON path. BFGS also writes the successful endpoint as XYZ.")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    source = args.input or HERE / f"geometry/initial/butadiene_{args.state}_initial.xyz"
    stem = f"butadiene_{args.state}_{args.xc}"
    output = args.output or HERE / "results" / f"{stem}{'' if args.check_only else '_optimization'}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    symbols, coords = read_xyz(source)
    lib.num_threads(args.threads)
    if args.check_only:
        row, _ = evaluate(symbols, coords / BOHR, args.xc, args.state)
        success = True
    else:
        row, success = optimize(symbols, coords / BOHR, args.xc, args.state, output)
    row.update(input_xyz=source.name, check_only=args.check_only)
    output.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    print(f"{args.state} {args.xc}: {row['energy_Eh']:.10f} Eh, root {row['selected_root']}, "
          f"BLA={row['bla_A']:+.6f} Å, max|g|={row['gradient_max_Eh_bohr']:.3e} Eh/Bohr", flush=True)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())

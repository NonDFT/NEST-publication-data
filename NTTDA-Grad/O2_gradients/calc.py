"""Compute the O2 state-resolved bond derivatives in Table 1."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from pyscf import gto, lib
from pyscf.data.nist import HARTREE2EV
import nest
from nest.grad.nttda import _displaced_reference
from nest.grad.nttda.common import orbital_spaces
from nest.grad.nttda.delta_s_zero import same_spin_slices

HERE = Path(__file__).resolve().parent
FUNCTIONALS = ("SVWN", "BLYP", "B3LYP", "TPSS")
STEPS = (0.001, 0.0005)
TERMS = {
    -1: (("1Delta_g", (1, 2)), ("1Sigma_g+", (3,)), ("1Sigma_u-", (4,))),
    0: (("3Sigma_g-", (1,)), ("3Pi_g", (2, 3)), ("3Delta_u", (4, 5))),
    1: (("5Sigma_u-", (1,)), ("5Pi_g", (2, 3)), ("5Sigma_g-", (4,))),
}


def table_terms(xc, ds):
    if xc == "SVWN" and ds == 0:
        return (*TERMS[0][:2], ("3Delta_u", (5, 6)))
    return TERMS[ds]


def solve(mf, ds, group_tol):
    td = mf.NTTDA().set(deltaS=ds, nobeta=False, verbose=0)
    generator = {-1: td.gen_vind_sfd, 0: td.gen_vind_sc, 1: td.gen_vind_sfu}[ds]
    vind, diag = generator()
    matrix = np.asarray(vind(np.eye(len(diag)))).T
    asymmetry = float(np.max(abs(matrix - matrix.T)))
    if asymmetry > 1e-9:
        raise RuntimeError(f"Non-Hermitian NT-TDA action: {asymmetry:.3e}")
    energies, vectors = eigh(matrix)
    if ds == -1:
        # The spin-lowering reference component is a zero mode.
        keep = abs(energies) > 1e-8
        energies, vectors = energies[keep], vectors[:, keep]
    residual = float(np.max(abs(matrix @ vectors - vectors * energies)))
    if residual > 1e-9:
        raise RuntimeError(f"Invalid NT-TDA eigenpair residual: {residual:.3e}")
    spaces = orbital_spaces(td)
    nc, no, nv = map(len, (spaces.closed, spaces.open, spaces.virtual))
    shape = {-1: (nc + no, no + nv), 0: (len(diag),), 1: (nc, nv)}[ds]
    td.e = energies
    td.xy = [(x.reshape(shape), 0) for x in vectors.T]
    td.converged = np.ones(len(energies), dtype=bool)
    td.nstates = len(energies)
    groups = []
    for i, energy in enumerate(energies):
        if groups and energy - energies[groups[-1][0]] < group_tol:
            groups[-1].append(i)
        else:
            groups.append([i])
    diagnostics = dict(dimension=len(diag), max_residual=residual, action_asymmetry=asymmetry)
    return td, groups, diagnostics


def mapped_vectors(base, displaced):
    # Cross-geometry AO overlap accounts for MO phases and degenerate rotations.
    sp = orbital_spaces(base)
    c, o, v = sp.closed, sp.open, sp.virtual
    overlap = (base._scf.mo_coeff.T @ gto.intor_cross("int1e_ovlp", base.mol, displaced.mol)
               @ displaced._scf.mo_coeff)

    def transform(x, left, right):
        return overlap[np.ix_(left, left)] @ x @ overlap[np.ix_(right, right)].T

    vectors = []
    for x, _ in displaced.xy:
        if base.deltaS == -1:
            y = transform(x, np.r_[c, o], np.r_[o, v])
        elif base.deltaS == 1:
            y = transform(x, c, v)
        else:
            slices = same_spin_slices(sp)
            y = x.copy()
            for block, left, right in (("CO", c, o), ("CV", c, v), ("OV", o, v), ("CV0", c, v)):
                sl = slices[block]
                y[sl] = transform(x[sl].reshape(len(left), len(right)), left, right).ravel()
        vectors.append(y.ravel())
    return np.asarray(vectors).T


def benchmark(xc, group_tol):
    mol = gto.M(atom="O 0 0 -1; O 0 0 1", unit="Bohr", basis="6-31G", spin=2, verbose=0)
    mf = mol.ROKS(xc=xc).average_occ().set(conv_tol=1e-13, conv_tol_grad=1e-10,
                                         max_cycle=200, chkfile=None)
    mf.grids.level = 5
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"{xc} central SCF did not converge")
    bases = {ds: solve(mf, ds, group_tol) for ds in TERMS}
    rows = []
    grouping = {}
    for ds, (td, groups, solver) in bases.items():
        terms = table_terms(xc, ds)
        expected = [roots for _, roots in terms]
        if xc == "SVWN" and ds == 0:
            expected.insert(2, (4,))
        actual = [tuple(i + 1 for i in group) for group in groups[:len(expected)]]
        if actual != expected:
            raise RuntimeError(f"{xc}, deltaS={ds}: expected groups {expected}, obtained {actual}")
        grouping[ds] = [dict(roots=list(roots),
                             splitting_Eh=float(np.ptp(td.e[np.array(roots) - 1])))
                        for roots in actual]
        for term, roots in terms:
            gradients = np.asarray([td.Gradients().set(fixed_grid=True).kernel(state=i)
                                    for i in roots])
            bond = (gradients[:, 1, 2] - gradients[:, 0, 2]) / 2
            omega = float(np.mean(td.e[np.array(roots) - 1]))
            rows.append(dict(xc=xc, deltaS=ds, term=term, roots=list(roots),
                             degeneracy=len(roots), omega_hartree=omega, omega_ev=omega * HARTREE2EV,
                             reference_energy_hartree=float(mf.e_tot),
                             total_energy_hartree=float(mf.e_tot + omega), analytic=float(bond.mean()),
                             gradient_spread=float(np.ptp(bond)), cartesian_gradients=gradients.tolist(),
                             solver=solver, finite_differences=[]))
    for step in STEPS:
        displaced = {}
        for sign in (-1, 1):
            coords = mol.atom_coords()
            coords[:, 2] += np.array([-1, 1]) * sign * step / 2
            moved = mol.set_geom_(coords, unit="Bohr", inplace=False)
            ref = _displaced_reference(mf, moved, fixed_grid=True)
            ref.kernel(dm0=mf.make_rdm1())
            if not ref.converged:
                raise RuntimeError(f"{xc} displaced SCF failed at {sign * step:g} Bohr")
            displaced[sign] = {}
            for ds in TERMS:
                td, groups, _ = solve(ref, ds, group_tol)
                displaced[sign][ds] = td, groups, mapped_vectors(bases[ds][0], td)
        for row in rows:
            ds = row["deltaS"]
            base = bases[ds][0]
            vectors = np.array([base.xy[i - 1][0].ravel() for i in row["roots"]])
            energies, matches = [], []
            for sign in (-1, 1):
                td, groups, mapped = displaced[sign][ds]
                candidates = [
                    (float(np.linalg.svd(vectors @ mapped[:, group], compute_uv=False).min()), group)
                    for group in groups if len(group) == len(vectors)
                ]
                overlap, group = max(candidates, key=lambda candidate: candidate[0])
                if overlap < 0.98:
                    raise RuntimeError(f"Lost {xc} {row['term']} at {sign * step:g} Bohr: {overlap:.6f}")
                energies.append(float(td._scf.e_tot + np.mean(td.e[group])))
                matches.append(dict(roots=[i + 1 for i in group], minimum_subspace_overlap=overlap))
            numerical = (energies[1] - energies[0]) / (2 * step)
            difference = row["analytic"] - numerical
            row["finite_differences"].append(dict(
                step_bohr=step, numerical=numerical, signed_difference=difference,
                absolute_error=abs(difference), energies_minus_plus_hartree=energies, matching=matches))
    return rows, grouping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--xc", nargs="+", choices=FUNCTIONALS, default=FUNCTIONALS)
    parser.add_argument("--group-tol", type=float, default=1e-6)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.group_tol <= 0:
        parser.error("Thread count and group tolerance must be positive")
    outputs = {xc: args.output / f"{xc}.json" for xc in args.xc}
    if not args.overwrite:
        for path in outputs.values():
            if path.exists():
                raise FileExistsError(f"{path} already exists. Use --overwrite to replace it.")
    lib.num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    for xc, output in outputs.items():
        start = perf_counter()
        print(f"Calculating {xc}", flush=True)
        rows, grouping = benchmark(xc, args.group_tol)
        data = dict(system="O2", basis="6-31G", bond_length_bohr=2, reference="triplet SAOSCF",
                    fixed_grid=True, grid_level=5, group_tolerance_Eh=args.group_tol,
                    gradient_unit="Eh/Bohr", nest_version=nest.__version__, grouping=grouping,
                    rows=rows, seconds=perf_counter() - start)
        with output.open("w" if args.overwrite else "x") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"{xc}: {len(rows)} terms in {data['seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()

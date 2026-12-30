"""Fixed-grid directional gradient checks for the three SI doublet states."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, lib, symm
from pyscf.scf import hf_symm
import nest
from nest.grad.nttda import _aligned_amplitudes, _displaced_reference
from nest.grad.nttda.common import orbital_spaces
from nest.grad.nttda.delta_s_zero import same_spin_slices

HERE = Path(__file__).resolve().parent
STEP = 2e-4


def solve(mf, dm=None):
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError("Doublet SCF did not converge")
    td = mf.NTTDA().set(deltaS=0, nobeta=False, nstates=12, conv_tol=1e-8,
                        lindep=1e-20, max_cycle=500)
    td.kernel()
    if not np.all(td.converged):
        raise RuntimeError("Doublet NT-TDA did not converge")
    return td


def select_root(td, target, ordinal):
    mf = td._scf
    group = mf.mol.groupname
    orb = hf_symm.get_orbsym(mf.mol, mf.mo_coeff)
    ref = hf_symm.get_wfnsym(mf, mf.mo_coeff, mf.mo_occ, orb)
    spaces = orbital_spaces(td)
    c, o, v = (orb[idx] for idx in (spaces.closed, spaces.open, spaces.virtual))
    pairs = {"CO": (c, o), "CV": (c, v), "OO": (o, o), "OV": (o, v), "CV0": (c, v)}
    ids = np.empty(td.xy[0][0].size, dtype=int)
    for block, (left, right) in pairs.items():
        excitations = symm.direct_prod(left, right, group).ravel()
        # PySCF uses a negative sentinel for ambiguous linear-group products.
        labels = np.full(excitations.shape, -1, dtype=int)
        valid = excitations >= 0
        labels[valid] = symm.direct_prod(excitations[valid], np.array([ref]), group).ravel()
        ids[same_spin_slices(spaces)[block]] = labels
    target_id = symm.irrep_name2id(group, target)
    matches = []
    for i, (x, _) in enumerate(td.xy):
        weights = np.abs(x.ravel())**2
        assigned = weights[ids >= 0].sum()
        # The archive classifies linear-group roots by assignable weight.
        # Unresolved products of two degenerate irreps can carry substantial weight.
        if assigned > 1e-8 and weights[ids == target_id].sum() > 0.9 * assigned:
            matches.append(i)
    if len(matches) < ordinal:
        raise RuntimeError(f"Cannot find {target} state {ordinal}: {matches}")
    return matches[ordinal - 1]


def calculate(case):
    coords = np.asarray(case["coords_angstrom"])
    direction = np.asarray(case["direction"]).reshape(coords.shape)
    if not np.isclose(np.linalg.norm(direction), 1, rtol=0, atol=1e-14):
        raise ValueError("Expected a unit displacement direction")
    mol = gto.M(atom=list(zip(case["atoms"], coords)), unit="Angstrom",
                basis=case["basis"], charge=1, spin=1, symmetry=True, verbose=0)
    mf = mol.ROKS(xc="B3LYP").average_occ().set(
        conv_tol=1e-11, conv_tol_grad=1e-9, max_cycle=240, chkfile=None)
    mf.grids.level = 5
    td = solve(mf)
    root = select_root(td, case["symmetry"], case["ordinal"])
    grad = td.Gradients().set(fixed_grid=True, cphf_conv_tol=1e-10, cphf_max_cycle=300)
    gradient = grad.kernel(state=root + 1)
    analytic = float(np.dot(gradient.ravel(), direction.ravel()))
    vector = td.xy[root][0].ravel()
    energies, matches = [], []
    for sign in (-1, 1):
        moved = mol.set_geom_(mol.atom_coords() + sign * STEP * direction,
                              unit="Bohr", inplace=False)
        displaced = _displaced_reference(mf, moved, fixed_grid=True)
        moved_td = solve(displaced, mf.make_rdm1())
        overlaps = np.abs(_aligned_amplitudes(td, moved_td) @ (vector / np.linalg.norm(vector)))
        match = int(np.argmax(overlaps))
        if overlaps[match] < 0.98:
            raise RuntimeError(f"Lost displaced target root: overlap {overlaps[match]:.6f}")
        energies.append(float(displaced.e_tot + moved_td.e[match]))
        matches.append(dict(root=match + 1, overlap=float(overlaps[match])))
    numerical = (energies[1] - energies[0]) / (2 * STEP)
    return dict(**case, group=mol.groupname, root=root + 1, analytic=analytic,
                numerical=numerical, absolute_error=abs(analytic - numerical),
                cartesian_gradient=gradient.tolist(), energies_minus_plus_Eh=energies,
                matching_minus_plus=matches)


def main():
    inputs = json.loads((HERE / "directional_inputs.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=inputs, default=list(inputs))
    parser.add_argument("--output", type=Path, default=HERE / "results/odd_electron_fd.json")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    lib.num_threads(args.threads)
    rows = {}
    for name in args.cases:
        rows[name] = calculate(inputs[name])
        print(f"{name}: {rows[name]['absolute_error']:.3e} Eh/Bohr", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = dict(nest_version=nest.__version__, xc="B3LYP", grid_level=5, fixed_grid=True,
                step_bohr=STEP, gradient_unit="Eh/Bohr", cases=rows)
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()

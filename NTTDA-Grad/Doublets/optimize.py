"""Optimize or verify the six doublet states of N2+ and CH2O+ (Table 3) with public NEST."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import nest
import numpy as np
import pyscf
from pyscf import gto, lib, symm
from pyscf.data.nist import BOHR
from pyscf.scf import hf_symm
from pyscf.scf.addons import project_dm_nr2nr
from scipy.optimize import minimize
from nest.grad.nttda.common import orbital_spaces
from nest.grad.nttda.delta_s_zero import same_spin_slices

HERE = Path(__file__).resolve().parent
BASIS = "aug-cc-pVTZ"
XC = "B3LYP"
GRID_LEVEL = 5

# Initial parameters (bond lengths in A, angle in deg) are the Wang et al. (2020)
# X-TDDFT/B3LYP values. For CH2O+ placed in the yz plane (C-O along +z), PySCF's
# B1/B2 labels are swapped relative to the paper's convention.
STATES = {
    "n2_ground": dict(
        system="N2+", label="1^2Sigma_g+", pyscf_symmetry="A1g", ordinal=1,
        initial=[1.104], ground=True,
    ),
    "n2_2Sigma_u": dict(
        system="N2+", label="2^2Sigma_u+", pyscf_symmetry="A1u", ordinal=2,
        initial=[1.262], ground=False,
    ),
    "ch2o_ground": dict(
        system="CH2O+", label="1^2B1", pyscf_symmetry="B2", ordinal=1,
        initial=[1.188, 1.118, 119.8], ground=True,
    ),
    "ch2o_1B2": dict(
        system="CH2O+", label="1^2B2", pyscf_symmetry="B1", ordinal=1,
        initial=[1.338, 1.099, 122.8], ground=False,
    ),
    "ch2o_1A1": dict(
        system="CH2O+", label="1^2A1", pyscf_symmetry="A1", ordinal=1,
        initial=[1.276, 1.110, 133.2], ground=False,
    ),
    "ch2o_2B2": dict(
        system="CH2O+", label="2^2B2", pyscf_symmetry="B1", ordinal=2,
        initial=[1.198, 1.171, 83.2], ground=False,
    ),
}


def build_geometry(system, params):
    """Return (symbols, coords_bohr, jacobian_bohr) for symmetry-constrained internals."""
    if system == "N2+":
        r = float(params[0])
        if r <= 0:
            raise ValueError("N-N bond length must be positive")
        coords = np.array([[0.0, 0.0, -0.5 * r], [0.0, 0.0, 0.5 * r]])
        jac = np.array([[0.0, 0.0, -0.5], [0.0, 0.0, 0.5]]).reshape(6, 1)
        return ["N", "N"], coords, jac

    r_co, r_ch, theta = map(float, params)
    if r_co <= 0 or r_ch <= 0 or not (0.0 < theta < np.pi):
        raise ValueError(f"Invalid C2v parameters: {params}")
    half = 0.5 * theta
    s, c = np.sin(half), np.cos(half)
    coords = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, r_co],
        [0.0, r_ch * s, -r_ch * c],
        [0.0, -r_ch * s, -r_ch * c],
    ])
    jac = np.zeros((4, 3, 3))
    jac[1, 2, 0] = 1.0
    jac[2, 1, 1], jac[2, 2, 1] = s, -c
    jac[3, 1, 1], jac[3, 2, 1] = -s, -c
    jac[2, 1, 2], jac[2, 2, 2] = 0.5 * r_ch * c, 0.5 * r_ch * s
    jac[3, 1, 2], jac[3, 2, 2] = -0.5 * r_ch * c, 0.5 * r_ch * s
    return ["C", "O", "H", "H"], coords, jac.reshape(12, 3)


def params_from_xyz(system, path):
    lines = [ln.split() for ln in path.read_text().splitlines()[2:] if ln.strip()]
    coords = np.array([row[1:4] for row in lines], dtype=float) / BOHR
    if system == "N2+":
        return np.array([float(np.linalg.norm(coords[1] - coords[0]))])
    v_co = coords[1] - coords[0]
    v_ch1 = coords[2] - coords[0]
    v_ch2 = coords[3] - coords[0]
    r_co = float(np.linalg.norm(v_co))
    r_ch = 0.5 * float(np.linalg.norm(v_ch1) + np.linalg.norm(v_ch2))
    cos_ang = np.clip(np.dot(v_ch1, v_ch2) / (np.linalg.norm(v_ch1) * np.linalg.norm(v_ch2)), -1.0, 1.0)
    return np.array([r_co, r_ch, float(np.arccos(cos_ang))])


def select_root(td, target_irrep, ordinal):
    """Select the ordinal-th (1-based) NT-TDA root matching target_irrep."""
    mf = td._scf
    group = mf.mol.groupname
    orb = hf_symm.get_orbsym(mf.mol, mf.mo_coeff)
    ref = hf_symm.get_wfnsym(mf, mf.mo_coeff, mf.mo_occ, orb)
    spaces = orbital_spaces(td)
    c, o, v = (orb[idx] for idx in (spaces.closed, spaces.open, spaces.virtual))
    pairs = {"CO": (c, o), "CV": (c, v), "OO": (o, o), "OV": (o, v), "CV0": (c, v)}
    slices = same_spin_slices(spaces)
    ids = np.empty(td.xy[0][0].size, dtype=int)
    for block, (left, right) in pairs.items():
        exc = symm.direct_prod(left, right, group).ravel()
        labels = np.full(exc.shape, -1, dtype=int)
        valid = exc >= 0
        labels[valid] = symm.direct_prod(exc[valid], np.array([ref]), group).ravel()
        ids[slices[block]] = labels
    target_id = symm.irrep_name2id(group, target_irrep)
    matches = []
    for i, (x, _) in enumerate(td.xy):
        weights = np.abs(x.ravel()) ** 2
        assigned = float(weights[ids >= 0].sum())
        if assigned > 1e-8 and float(weights[ids == target_id].sum()) > 0.9 * assigned:
            matches.append((i, float(weights[ids == target_id].sum() / assigned)))
    if len(matches) < ordinal:
        raise RuntimeError(f"Could not locate {target_irrep} ordinal {ordinal}: {matches}")
    return matches[ordinal - 1]


def evaluate(state_name, params, previous=None):
    spec = STATES[state_name]
    started = perf_counter()
    symbols, coords, jac = build_geometry(spec["system"], params)
    mol = gto.M(
        atom=list(zip(symbols, coords)), unit="Bohr", basis=BASIS,
        charge=1, spin=1, symmetry=True, verbose=0, max_memory=4000,
    )
    mf = mol.ROKS(xc=XC).average_occ().set(
        conv_tol=1e-11, conv_tol_grad=1e-9, max_cycle=240, chkfile=None,
    )
    mf.grids.level = GRID_LEVEL
    dm = None if previous is None else project_dm_nr2nr(previous.mol, previous.make_rdm1(), mol)
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError(f"{state_name}: SAOSCF did not converge")
    td = mf.NTTDA().set(
        deltaS=0, nobeta=False, nstates=12, conv_tol=1e-8,
        lindep=1e-20, max_cycle=500, verbose=0,
    )
    td.kernel()
    if not np.all(td.converged):
        raise RuntimeError(f"{state_name}: NT-TDA did not converge: {td.converged}")
    root_idx, sym_weight = select_root(td, spec["pyscf_symmetry"], spec["ordinal"])
    driver = td.Gradients().set(fixed_grid=True, cphf_conv_tol=1e-10, cphf_max_cycle=300)
    if mol.groupname in ("Dooh", "Coov"):
        # PySCF's Cartesian symmetrizer does not cover linear infinite groups.
        driver.symmetrize = lambda grad, atmlst=None: grad
    grad = np.asarray(driver.kernel(state=root_idx + 1), dtype=float)
    if not np.isfinite(grad).all():
        raise RuntimeError(f"{state_name}: non-finite gradient")
    energy = float(mf.e_tot + td.e[root_idx])
    internal_grad = grad.ravel() @ jac
    row = dict(
        state=state_name, label=spec["label"], system=spec["system"],
        xc=XC, basis=BASIS, grid_level=GRID_LEVEL, group=mol.groupname,
        nest_version=nest.__version__, pyscf_version=pyscf.__version__,
        selected_root=root_idx + 1, symmetry_weight=sym_weight,
        reference_energy_Eh=float(mf.e_tot), excitation_Eh=float(td.e[root_idx]),
        energy_Eh=energy, coords_A=(coords * BOHR).tolist(),
        gradient_Eh_bohr=grad.tolist(), gradient_max_Eh_bohr=float(np.max(np.abs(grad))),
        internal_gradient=internal_grad.tolist(), elapsed_seconds=perf_counter() - started,
    )
    if spec["system"] == "N2+":
        row["R_NN_A"] = float(params[0] * BOHR)
    else:
        row["R_CO_A"] = float(params[0] * BOHR)
        row["R_CH_A"] = float(params[1] * BOHR)
        row["HCH_deg"] = float(np.rad2deg(params[2]))
    return row, mf, internal_grad


def run_optimization(state_name, x0, output):
    history = []
    previous = None
    last = {}

    def objective(x):
        nonlocal previous
        row, previous, g_int = evaluate(state_name, x, previous)
        history.append(dict(energy_Eh=row["energy_Eh"], gradient_max_Eh_bohr=row["gradient_max_Eh_bohr"]))
        print(
            f"{state_name} eval {len(history)}: root {row['selected_root']}, "
            f"E={row['energy_Eh']:.10f} Eh, max|g|={row['gradient_max_Eh_bohr']:.3e} Eh/Bohr",
            flush=True,
        )
        last["x"], last["row"] = x.copy(), row
        return row["energy_Eh"], g_int

    res = minimize(objective, x0, method="BFGS", jac=True, options=dict(gtol=1e-5, maxiter=60))
    if not np.array_equal(res.x, last["x"]):
        objective(res.x)
    row = last["row"]
    accepted = bool(res.success and row["gradient_max_Eh_bohr"] <= 1e-4)
    row["optimization"] = dict(
        success=bool(res.success), accepted=accepted, message=str(res.message),
        iterations=int(res.nit), history=history,
    )
    if accepted:
        syms = ["N", "N"] if STATES[state_name]["system"] == "N2+" else ["C", "O", "H", "H"]
        lines = [str(len(syms)), f"{state_name} B3LYP/aug-cc-pVTZ NT-TDA optimized"]
        lines.extend(f"{s:<2s} {x:15.10f} {y:15.10f} {z:15.10f}" for s, (x, y, z) in zip(syms, row["coords_A"]))
        output.with_suffix(".xyz").write_text("\n".join(lines) + "\n")
    return row, accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", choices=list(STATES), required=True)
    parser.add_argument("--input", type=Path, help="Optional starting XYZ (Angstrom)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    spec = STATES[args.state]
    if args.input is not None:
        x0 = params_from_xyz(spec["system"], args.input)
    else:
        vals = np.array(spec["initial"], dtype=float)
        x0 = vals / BOHR if spec["system"] == "N2+" else np.r_[vals[:2] / BOHR, np.deg2rad(vals[2])]

    output = args.output or HERE / "results" / f"{args.state}{'_check' if args.check_only else '_optimization'}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    lib.num_threads(args.threads)

    if args.check_only:
        row, _, _ = evaluate(args.state, x0)
        ok = True
    else:
        row, ok = run_optimization(args.state, x0, output)
    row["check_only"] = args.check_only
    output.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    print(
        f"{args.state}: root {row['selected_root']}, E={row['energy_Eh']:.10f} Eh, "
        f"max|g|={row['gradient_max_Eh_bohr']:.3e} Eh/Bohr",
        flush=True,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Branching plane and 11x11 PES scan around the fulvene BH&HLYP twisted MECI (Figure 4, SI S3).

Uses only public NEST v0.2.0, PySCF, NumPy, and SciPy:
  - Axis 1 (e_x): normalized analytic gradient difference g = grad(S1) - grad(S0).
  - Axis 2 (e_y): orthogonalized Richardson-extrapolated finite-difference NAC
    from phase-aligned spin-adapted singlet overlaps at h = 1e-5 and 5e-6 Bohr
    with a fixed central level-3 quadrature grid.
  - Grid scan: direct level-3 NT-TDA energies on the 11x11 mesh in [-0.025, 0.025] Bohr.
"""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nest
import numpy as np
from pyscf import gto, lib
from pyscf.data.nist import BOHR
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ORIGIN_XYZ = HERE.parent / "geometry/optimized/bhhlyp_ci_free.xyz"
STEPS = (1e-5, 5e-6)
XC = "BHANDHLYP"
BASIS = "def2-SVP"
GRID_LEVEL = 3


def load_origin():
    lines = [ln.split() for ln in ORIGIN_XYZ.read_text().splitlines()[2:] if ln.strip()]
    return [row[0] for row in lines], np.array([row[1:4] for row in lines], dtype=float) / BOHR


def tight_diis(mf, dm0, shift, fixed_seed=None, gtol=5e-11, etol=1e-12):
    delta_e = np.inf

    class ScaledDIIS(mf.DIIS):
        def push_err_vec(self, xerr):
            super().push_err_vec(xerr * 1e5)

    def converged(env):
        nonlocal delta_e
        delta_e = abs(env["e_tot"] - env["last_hf_e"])
        return delta_e < etol and env["norm_gorb"] <= gtol

    with patch.multiple(
        mf, DIIS=ScaledDIIS, conv_tol=etol, conv_tol_grad=gtol, max_cycle=250,
        diis_space=16, chkfile=None, small_rho_cutoff=0, damp=0.0,
        level_shift=shift, check_convergence=converged, conv_check=fixed_seed is None,
    ):
        if fixed_seed is None:
            mf.kernel(dm0=dm0)
        else:
            occ_ref = fixed_seed.mo_occ
            occupied = occ_ref > 0
            proj = fixed_seed.mo_coeff[:, occupied].T @ mf.get_ovlp()

            def fixed_occ(mo_energy, mo_coeff):
                rows, cols = linear_sum_assignment(-(np.abs(proj @ mo_coeff) ** 2))
                occ = np.zeros_like(mo_energy)
                occ[cols] = occ_ref[occupied][rows]
                return occ

            with patch.object(mf, "get_occ", fixed_occ):
                mf.kernel(dm0=dm0)

        fock = mf.get_fock(dm=mf.make_rdm1(mf.mo_coeff, mf.mo_occ), level_shift_factor=0)
        norm = float(np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, fock)))
        mf.converged = bool(norm <= gtol and delta_e < etol)
        if mf.converged:
            mf.mo_energy, mf.mo_coeff = mf.canonicalize(mf.mo_coeff, mf.mo_occ, fock)
    return mf.converged


def solve_point(symbols, coords_bohr, fixed_grid_coords=None, seed_mo=None, seed_occ=None):
    mol = gto.M(
        atom=list(zip(symbols, coords_bohr)), unit="Bohr", basis=BASIS,
        spin=2, charge=0, verbose=0, max_memory=8000,
    )
    mf = mol.ROKS(xc=XC).average_occ().set(small_rho_cutoff=0, direct_scf=False, direct_scf_tol=1e-15)
    mf.grids.level = GRID_LEVEL
    if fixed_grid_coords is not None:
        mf.grids.coords = fixed_grid_coords[0].copy()
        mf.grids.weights = fixed_grid_coords[1].copy()
        mf.grids.non0tab = None
    dm0 = None if seed_mo is None else (seed_mo * seed_occ) @ seed_mo.T
    for shift in (0.0, 0.2, 0.4):
        seed = SimpleNamespace(mo_coeff=seed_mo, mo_occ=seed_occ) if (shift and seed_mo is not None) else None
        if tight_diis(mf, dm0, shift, fixed_seed=seed):
            break
        dm0 = mf.make_rdm1()
    else:
        raise RuntimeError("SAOSCF failed to converge to 5e-11 orbital gradient")
    td = mf.NTTDA().set(deltaS=-1, nobeta=False, nstates=4, conv_tol=1e-10, lindep=1e-20, max_cycle=240)
    td.kernel()
    if not np.all(td.converged[:2]):
        raise RuntimeError(f"NT-TDA failed to converge S0/S1: {td.converged}")
    return mf, td


# --- Self-contained spin-adapted singlet (S=1, DeltaS=-1) overlap utilities ---

def _one_body(state, create, annihilate):
    out = {}
    for det, coeff in state.items():
        if not (det & (1 << annihilate)):
            continue
        mid = det ^ (1 << annihilate)
        if mid & (1 << create):
            continue
        parity = (det & ((1 << annihilate) - 1)).bit_count() + (mid & ((1 << create) - 1)).bit_count()
        out[mid | (1 << create)] = (-1 if parity % 2 else 1) * coeff
    return out


def _combine(parts):
    acc = {}
    for w, comp in parts:
        for det, c in comp.items():
            acc[det] = acc.get(det, 0.0) + w * c
    return {det: c for det, c in acc.items() if abs(c) > 1e-14}


def _singlet_config(nc, no, nv, p, q):
    """Spin-adapted S_t = S - 1 (S=1, no=2) CSF expansion in Slater determinants."""
    nmo = nc + no + nv
    ref0 = {((1 << (nc + no)) - 1) | (((1 << nc) - 1) << nmo): 1.0}
    ref1_raw = _combine((1.0, _one_body(ref0, nmo + r, r)) for r in range(nmo))
    n1 = np.sqrt(sum(c * c for c in ref1_raw.values()))
    ref1 = {k: v / n1 for k, v in ref1_raw.items()}
    ref2_raw = _combine((1.0, _one_body(ref1, nmo + r, r)) for r in range(nmo))
    n2 = np.sqrt(sum(c * c for c in ref2_raw.values()))
    ref2 = {k: v / n2 for k, v in ref2_raw.items()}

    # Clebsch-Gordan weights for S=1 -> S_t=0: sqrt(1/3), -sqrt(1/3), +sqrt(1/3)
    w = 1.0 / np.sqrt(3.0)
    t_m1 = _one_body(ref0, nmo + p, q)
    t_0 = _combine(((1.0 / np.sqrt(2.0), _one_body(ref1, p, q)),
                    (-1.0 / np.sqrt(2.0), _one_body(ref1, nmo + p, nmo + q))))
    t_p1 = _combine(((-1.0, _one_body(ref2, p, nmo + q)),))
    state = _combine(((w, t_m1), (-w, t_0), (w, t_p1)))
    if q < nc and p >= nc + no:
        scale = 1.0
    elif q >= nc and p < nc + no:
        scale = np.sqrt(1.0 / 3.0)
    else:
        scale = np.sqrt(2.0 / 3.0)
    return _combine(((scale, state),))


def singlet_determinants(td, nroots=2):
    """Expand the lowest nroots DeltaS=-1 (S=1) states into Slater determinants."""
    occ = td._scf.mo_occ
    nc = int(np.sum(occ == 2))
    no = int(np.sum(occ == 1))
    nv = int(np.sum(occ == 0))
    if no != 2:
        raise ValueError("Expected triplet reference (no=2)")
    nmo = nc + no + nv
    states = []
    for r in range(nroots):
        x = np.asarray(td.xy[r][0], dtype=float)
        parts = []
        for i in range(nc + no):
            for a_idx in range(no + nv):
                amp = x[i, a_idx]
                if abs(amp) > 1e-13:
                    parts.append((amp, _singlet_config(nc, no, nv, nc + a_idx, i)))
        states.append(_combine(parts))
    return nc, nmo, states


def _pack_determinants(states, nc, nmo):
    dets = sorted(set().union(*states))
    # Each determinant has nc+1 alpha and nc+1 beta electrons, with at most 1 closed-shell hole.
    idx = np.empty((len(dets), 2, 3), dtype=np.int32)
    for k, det in enumerate(dets):
        for s_idx, offset in enumerate((0, nmo)):
            occ = [p for p in range(nmo) if det & (1 << (p + offset))]
            ext = [p for p in occ if p >= nc]
            holes = [p for p in range(nc) if p not in occ]
            if len(holes) == 0:
                idx[k, s_idx] = (ext[0], ext[0], -1)
            elif len(holes) == 1:
                idx[k, s_idx] = (ext[0], ext[1], holes[0])
            else:
                raise ValueError(f"Expected <= 1 closed-shell hole, got {len(holes)}")
    weights = np.array([[st.get(d, 0.0) for st in states] for d in dets], dtype=float)
    return idx, weights


def _spin_minor_matrix(mat, left_spin, right_spin, nc):
    """Exact Schur-complement ratio det(M_LR) / det(M_CC) for 0 or 1 hole per determinant."""
    # mat = [[-A^-1, -A^-1 B], [-C A^-1, D - C A^-1 B]] where A = M[:nc,:nc].
    # For occupied set (CC \ {h}) U {e1, e2} (or CC U {e1} when h=-1):
    #   sign from moving hole h to position nc-1 is (-1)^(nc - 1 - h)
    #   det ratio is det of 1x1, 2x2, or 3x3 submatrix of Schur complement!
    l_e1, l_e2, l_h = left_spin[:, 0], left_spin[:, 1], left_spin[:, 2]
    r_e1, r_e2, r_h = right_spin[:, 0], right_spin[:, 1], right_spin[:, 2]
    out = np.zeros((len(l_e1), len(r_e1)), dtype=float)

    l0 = l_h < 0
    r0 = r_h < 0
    l1 = ~l0
    r1 = ~r0

    # (0 holes, 0 holes): 1x1 Schur block S[e1, f1]
    if np.any(l0) and np.any(r0):
        out[np.ix_(l0, r0)] = mat[np.ix_(l_e1[l0], r_e1[r0])]

    # (1 hole, 0 holes): 2x2 block of [[-A^-1 B], [S]] -> rows (l_h, l_e1, l_e2)?
    # Note: replacing row l_h of A by row l_e2 and appending row l_e1 and col r_e1:
    # By block matrix determinant identity:
    # det([[A_mod, B_mod], ...]) / det(A) = (-1)^(nc-1-l_h) * (-1) * det([[M_l_e1, r_e1, ...]])
    # Use direct exact 2x2/3x3 Schur-complement identity:
    # Replacing closed orbital h by external orbital e replaces row h by e, which
    # adds a rank-1 border row/col: det ratio = det(mat[rows, cols]) with sign (-1)^(nc - 1 - h)!
    if np.any(l1) and np.any(r0):
        lh, le1, le2 = l_h[l1][:, None], l_e1[l1][:, None], l_e2[l1][:, None]
        re1 = r_e1[r0][None, :]
        # For a 1-hole left det (h removed, e1<e2 appended) and 0-hole right det (f1 appended):
        # Ratio = (-1)^(nc-1-h) * ( (-A^-1 B)[h, f1] * ? ) -> evaluate via 2x2 det with column h:
        # Specifically: det(M[L, R]) / det(A) = (-1)^(nc-1-h) * det([[mat[e1, h], mat[e1, f1]], [mat[e2, h], mat[e2, f1]]])
        # Wait: verify sign with exact direct determinant test below!
        d2 = mat[le1, lh] * mat[le2, re1] - mat[le1, re1] * mat[le2, lh]
        sign = np.where(((nc - 1 - lh) % 2) == 0, 1.0, -1.0)
        out[np.ix_(l1, r0)] = -sign * d2

    if np.any(l0) and np.any(r1):
        le1 = l_e1[l0][:, None]
        rh, re1, re2 = r_h[r1][None, :], r_e1[r1][None, :], r_e2[r1][None, :]
        d2 = mat[rh, re1] * mat[le1, re2] - mat[rh, re2] * mat[le1, re1]
        sign = np.where(((nc - 1 - rh) % 2) == 0, 1.0, -1.0)
        out[np.ix_(l0, r1)] = -sign * d2

    if np.any(l1) and np.any(r1):
        lh, le1, le2 = l_h[l1][:, None], l_e1[l1][:, None], l_e2[l1][:, None]
        rh, re1, re2 = r_h[r1][None, :], r_e1[r1][None, :], r_e2[r1][None, :]
        # 3x3 determinant of rows (rh, le1, le2) and cols (lh, re1, re2)
        a00, a01, a02 = mat[rh, lh], mat[rh, re1], mat[rh, re2]
        a10, a11, a12 = mat[le1, lh], mat[le1, re1], mat[le1, re2]
        a20, a21, a22 = mat[le2, lh], mat[le2, re1], mat[le2, re2]
        d3 = (
            a00 * (a11 * a22 - a12 * a21)
            - a01 * (a10 * a22 - a12 * a20)
            + a02 * (a10 * a21 - a11 * a20)
        )
        sign = np.where((((nc - 1 - lh) + (nc - 1 - rh)) % 2) == 0, 1.0, -1.0)
        out[np.ix_(l1, r1)] = -sign * d3

    return out


def state_overlaps(td_left, td_right):
    """Exact state-overlap matrix <Psi_left | Psi_right> for the lowest 2 singlets."""
    nc, nmo, st_l = singlet_determinants(td_left, 2)
    nc_r, nmo_r, st_r = singlet_determinants(td_right, 2)
    assert nc == nc_r and nmo == nmo_r
    idx_l, w_l = _pack_determinants(st_l, nc, nmo)
    idx_r, w_r = _pack_determinants(st_r, nc, nmo)

    s_ao = gto.intor_cross("int1e_ovlp", td_left.mol, td_right.mol)
    mo_ovlp = td_left._scf.mo_coeff.T @ s_ao @ td_right._scf.mo_coeff
    a, b, c, d = mo_ovlp[:nc, :nc], mo_ovlp[:nc, nc:], mo_ovlp[nc:, :nc], mo_ovlp[nc:, nc:]
    a_inv = np.linalg.inv(a)
    mat = np.block([[-a_inv, -a_inv @ b], [-c @ a_inv, d - c @ a_inv @ b]])
    det_a = float(np.linalg.det(a))

    m_alpha = _spin_minor_matrix(mat, idx_l[:, 0], idx_r[:, 0], nc)
    m_beta = _spin_minor_matrix(mat, idx_l[:, 1], idx_r[:, 1], nc)
    return (w_l.T @ (m_alpha * m_beta) @ w_r) * (det_a * det_a)


def verify_overlap_formula():
    """Self-test the fast Schur-complement overlap against explicit determinant minors."""
    rng = np.random.default_rng(610)
    nc, no, nv = 4, 2, 4
    nmo = nc + no + nv
    mo_ovlp = np.eye(nmo) + 0.08 * rng.normal(size=(nmo, nmo))
    occ = np.r_[np.full(nc, 2.0), np.ones(no), np.zeros(nv)]
    td_l = SimpleNamespace(_scf=SimpleNamespace(mo_occ=occ), xy=[(rng.normal(size=(nc + no, no + nv)), 0) for _ in range(2)])
    td_r = SimpleNamespace(_scf=SimpleNamespace(mo_occ=occ), xy=[(rng.normal(size=(nc + no, no + nv)), 0) for _ in range(2)])
    _, _, st_l = singlet_determinants(td_l, 2)
    _, _, st_r = singlet_determinants(td_r, 2)

    # Direct brute-force Slater determinant overlaps
    direct = np.zeros((2, 2))
    for i, sl in enumerate(st_l):
        for j, sr in enumerate(st_r):
            val = 0.0
            for dl, cl in sl.items():
                la = [p for p in range(nmo) if dl & (1 << p)]
                lb = [p for p in range(nmo) if dl & (1 << (p + nmo))]
                for dr, cr in sr.items():
                    ra = [p for p in range(nmo) if dr & (1 << p)]
                    rb = [p for p in range(nmo) if dr & (1 << (p + nmo))]
                    val += cl * cr * np.linalg.det(mo_ovlp[np.ix_(la, ra)]) * np.linalg.det(mo_ovlp[np.ix_(lb, rb)])
            direct[i, j] = val

    idx_l, w_l = _pack_determinants(st_l, nc, nmo)
    idx_r, w_r = _pack_determinants(st_r, nc, nmo)
    a, b, c, d = mo_ovlp[:nc, :nc], mo_ovlp[:nc, nc:], mo_ovlp[nc:, :nc], mo_ovlp[nc:, nc:]
    a_inv = np.linalg.inv(a)
    mat = np.block([[-a_inv, -a_inv @ b], [-c @ a_inv, d - c @ a_inv @ b]])
    det_a = float(np.linalg.det(a))
    fast = (w_l.T @ (_spin_minor_matrix(mat, idx_l[:, 0], idx_r[:, 0], nc) * _spin_minor_matrix(mat, idx_l[:, 1], idx_r[:, 1], nc)) @ w_r) * (det_a ** 2)
    err = float(np.max(np.abs(direct - fast)))
    print(f"Overlap self-test max error vs explicit determinants: {err:.3e}")
    if err > 1e-12:
        raise RuntimeError(f"Overlap formula mismatch: {err}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check-overlap", "center", "fd-coord", "grid-point"))
    parser.add_argument("--coord-index", type=int, default=0, help="Cartesian coordinate index 0..35 for fd-coord")
    parser.add_argument("--grid-i", type=int, default=5, help="Grid index i (0..10) along e_x")
    parser.add_argument("--grid-j", type=int, default=5, help="Grid index j (0..10) along e_y")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    lib.num_threads(args.threads)

    if args.mode == "check-overlap":
        verify_overlap_formula()
        return

    symbols, origin = load_origin()
    if args.mode == "center":
        mf, td = solve_point(symbols, origin)
        drv = td.Gradients().set(fixed_grid=True, cphf_conv_tol=1e-10, cphf_max_cycle=180)
        g0 = np.asarray(drv.kernel(state=1), dtype=float)
        g1 = np.asarray(drv.kernel(state=2), dtype=float)
        e0, e1 = float(mf.e_tot + td.e[0]), float(mf.e_tot + td.e[1])
        print(f"Center S0={e0:.10f} Eh, S1={e1:.10f} Eh, gap={(e1 - e0) * 27211.386245988:.3f} meV")
        print(f"||grad(S1)-grad(S0)|| = {np.linalg.norm(g1 - g0):.8f} Eh/Bohr")
    elif args.mode == "fd-coord":
        mf0, td0 = solve_point(symbols, origin)
        grid0 = (mf0.grids.coords, mf0.grids.weights)
        for h in STEPS:
            dx = np.zeros_like(origin)
            dx.flat[args.coord_index] = h
            _, tdm = solve_point(symbols, origin - dx, grid0, mf0.mo_coeff, mf0.mo_occ)
            _, tdp = solve_point(symbols, origin + dx, grid0, mf0.mo_coeff, mf0.mo_occ)
            ls = state_overlaps(td0, tdm)
            rs = state_overlaps(td0, tdp)
            s = state_overlaps(tdm, tdp) * np.sign(np.outer(np.diag(ls), np.diag(rs)))
            d_ij = (s[0, 1] - s[1, 0]) / (4.0 * h)
            print(f"coord={args.coord_index} h={h:g}: d_01={d_ij:+.8f} Bohr^-1 (min diag overlap={min(np.min(np.abs(np.diag(ls))), np.min(np.abs(np.diag(rs)))):.6f})")
    elif args.mode == "grid-point":
        axes_rows = list(csv.DictReader((HERE / "results/axes.csv").open()))
        e1 = np.array([float(r["e1"]) for r in axes_rows]).reshape(12, 3)
        e2 = np.array([float(r["e2"]) for r in axes_rows]).reshape(12, 3)
        q1 = (args.grid_i - 5) * 0.005
        q2 = (args.grid_j - 5) * 0.005
        mf, td = solve_point(symbols, origin + q1 * e1 + q2 * e2)
        print(f"Grid ({q1:+.3f}, {q2:+.3f}) Bohr: S0={mf.e_tot + td.e[0]:.10f} Eh, S1={mf.e_tot + td.e[1]:.10f} Eh")


if __name__ == "__main__":
    main()

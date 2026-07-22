#!/usr/bin/env python
"""Compute the spin-resolved SOMO kernel elements for NO and H."""

import numpy as np
from nest.sftda.numint2c_sftd import mcfun_eval_xc_adapter_sf
from pyscf import ao2mo, dft, gto, lib


BASIS = "aug-cc-pvtz"
XC = "svwn"
T_VALUES = (0, 0.5, 0.9, 0.99, 0.999, 1.0)
COLLINEAR_SAMPLES = 50

SYSTEMS = {
    "NO": """
N    0.00000000    0.00000000   -0.61265537
O    0.00000000    0.00000000    0.53636163
""",
    "H": "H  0.00000000  0.00000000  0.00000000",
}


def build_reference(label, atom):
    """Run ROKS without symmetry, using the second-order solver if needed."""
    mol = gto.M(
        atom=atom,
        basis=BASIS,
        charge=0,
        spin=1,
        unit="Angstrom",
        symmetry=False,
        verbose=0,
    )
    mf = dft.ROKS(mol)
    mf.xc = XC
    mf.kernel()
    solver = "default ROKS"

    if not mf.converged:
        print(f"{label}: default ROKS did not converge; switching to second order.")
        mf = mf.newton()
        mf.kernel()
        solver = "second-order ROKS"

    if not mf.converged:
        raise RuntimeError(f"{label}: ROKS did not converge")

    somo_indices = np.flatnonzero(np.isclose(mf.mo_occ, 1.0, atol=1e-6))
    if len(somo_indices) != 1:
        raise RuntimeError(
            f"{label}: expected one SOMO, found {somo_indices.tolist()}"
        )

    print(f"{label}: {solver} converged")
    print(f"SCF energy = {mf.e_tot:.15f} Hartree")
    print(f"SOMO index = {somo_indices[0]} (zero-based)")
    return mf, int(somo_indices[0])


def somo_coulomb_integral(mf, somo_index):
    orbital = mf.mo_coeff[:, somo_index : somo_index + 1]
    return float(
        ao2mo.general(
            mf.mol,
            (orbital, orbital, orbital, orbital),
            compact=False,
        ).item()
    )


def compute_kernel_row(mf, somo_index, t):
    """Evaluate the four Hxc kernel elements at one magnetization scale."""
    mol = mf.mol
    ni = mf._numint
    xctype = ni._xc_type(mf.xc)
    if xctype != "LDA":
        raise ValueError(f"This script requires an LDA functional, got {xctype}")

    orbital = mf.mo_coeff[:, somo_index : somo_index + 1]
    density_matrix = mf.to_uks().make_rdm1()
    make_rho = ni._gen_rho_evaluator(
        mol,
        density_matrix,
        hermi=1,
        with_lapl=False,
    )[0]

    noncollinear_ni = dft.numint2c.NumInt2C()
    noncollinear_ni.collinear = "mcol"
    noncollinear_ni.collinear_samples = COLLINEAR_SAMPLES
    evaluate_sf_xc = mcfun_eval_xc_adapter_sf(noncollinear_ni, mf.xc)

    xc_aaaa = 0.0
    xc_bbbb = 0.0
    xc_aabb = 0.0
    xc_baba = 0.0
    max_memory = max(2000, mf.max_memory * 0.8 - lib.current_memory()[0])

    for ao, mask, weight, _coords in ni.block_loop(
        mol,
        mf.grids,
        mol.nao_nr(),
        0,
        max_memory,
    ):
        rho_alpha = make_rho(0, ao, mask, xctype)
        rho_beta = make_rho(1, ao, mask, xctype)
        rho_total = rho_alpha + rho_beta
        rho_z = rho_alpha - rho_beta
        rho_t_alpha = 0.5 * (rho_total + t * rho_z)
        rho_t_beta = 0.5 * (rho_total - t * rho_z)

        fxc_sc = ni.eval_xc_eff(
            mf.xc,
            (rho_t_alpha, rho_t_beta),
            deriv=2,
            xctype=xctype,
        )[2][:, 0, :, 0]
        fxc_sf = evaluate_sf_xc(
            mf.xc,
            np.asarray((rho_total, t * rho_z)),
            deriv=2,
            xctype=xctype,
        )[2][0, 0]

        phi = np.dot(ao, orbital).ravel()
        pair_density_squared = phi**4
        weighted_pair = weight * pair_density_squared
        xc_aaaa += np.dot(weighted_pair, fxc_sc[0, 0])
        xc_bbbb += np.dot(weighted_pair, fxc_sc[1, 1])
        xc_aabb += np.dot(weighted_pair, fxc_sc[0, 1])
        xc_baba += np.dot(weighted_pair, 2.0 * fxc_sf)

    coulomb = somo_coulomb_integral(mf, somo_index)
    return (
        xc_aaaa + coulomb,
        xc_bbbb + coulomb,
        xc_aabb + coulomb,
        xc_baba,
    )


def run_system(label, atom):
    mf, somo_index = build_reference(label, atom)
    print(" t        K_aaaa        K_bbbb        K_aabb        K_baba")
    for t in T_VALUES:
        values = compute_kernel_row(mf, somo_index, t)
        print(
            f"{t:5.3f}  "
            f"{values[0]: .8e}  {values[1]: .8e}  "
            f"{values[2]: .8e}  {values[3]: .8e}"
        )
    print()


def main():
    for label, atom in SYSTEMS.items():
        run_system(label, atom)


if __name__ == "__main__":
    main()

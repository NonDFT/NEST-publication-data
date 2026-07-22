"""Reproduce the three O2 columns in the NT-TDA manuscript."""

import numpy as np
from pyscf import gto
from pyscf.data.nist import HARTREE2EV

from nest import nttda  # Registers ROKS.NTTDA.
from spin_adapted_tda import TDA_SASF as SpinAdaptedTDA
from spin_unpolarized import TDA_SASF as SpinUnpolarizedTDA


BOND_LENGTH = 1.208  # Angstrom
BASIS = "cc-pVTZ"
XC = "svwn"
SF_SAMPLES = 50
N_STATES = 5


def run_process_method(method, mf):
    td = method(mf, collinear_samples=SF_SAMPLES, remove=True)
    td.nstates = N_STATES
    td.verbose = 0
    energies, _ = td.kernel()
    return np.asarray(energies) * HARTREE2EV


def run_nttda(mf):
    td = mf.NTTDA()
    td.deltaS = -1
    td.nstates = N_STATES
    td.verbose = 0
    energies, _ = td.kernel()
    return np.asarray(energies) * HARTREE2EV


def select_process_states(energies):
    # Ordering: 1Sigma_u-, redundant zero root, two 1Delta_g
    # components, and 1Sigma_g+.
    return np.mean(energies[2:4]), energies[4], energies[0]


def select_nttda_states(energies):
    # NEST removes the redundant zero root from the reported spectrum.
    return np.mean(energies[0:2]), energies[2], energies[3]


def main():
    mol = gto.M(
        atom=f"O 0 0 0; O 0 0 {BOND_LENGTH}",
        basis=BASIS,
        spin=2,
        symmetry=False,
        verbose=0,
    )
    mf = mol.ROKS(xc=XC)
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("The O2 ROKS reference did not converge.")

    conventional = run_process_method(SpinAdaptedTDA, mf)
    spin_unpolarized = run_process_method(SpinUnpolarizedTDA, mf)
    nt_tda = run_nttda(mf)

    rows = (
        ("Spin-adapted TDA", select_process_states(conventional)),
        ("Spin-unpolarized", select_process_states(spin_unpolarized)),
        ("NT-TDA", select_nttda_states(nt_tda)),
    )

    print(f"O2, R = {BOND_LENGTH:.3f} Angstrom, {XC}/{BASIS}")
    print(f"{'Scheme':<21s} {'1Delta_g':>11s} {'1Sigma_g+':>11s} {'1Sigma_u-':>11s}")
    for label, values in rows:
        print(f"{label:<21s} {values[0]:11.6f} {values[1]:11.6f} {values[2]:11.6f}")


if __name__ == "__main__":
    main()

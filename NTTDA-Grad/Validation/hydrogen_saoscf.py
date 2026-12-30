"""Hydrogen PBE/cc-pVTZ Fock expectations and lowest NT-TDA roots."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, lib
from pyscf.data.nist import HARTREE2EV
import nest

HERE = Path(__file__).resolve().parent


def calculate():
    mol = gto.M(atom="H 0 0 0", charge=0, spin=1, basis="cc-pVTZ", verbose=0)
    rows = {}
    for method, mf in (
        ("ROKS", mol.ROKS(xc="PBE")),
        ("UKS", mol.UKS(xc="PBE")),
        ("SAOSCF", mol.ROKS(xc="PBE").average_occ()),
    ):
        mf.chkfile = None
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"{method} SCF did not converge")
        row = rows[method] = {}
        if method == "SAOSCF":
            row["canonical_1s_Eh"] = float(mf.mo_energy[mf.mo_occ > 0][0])
        else:
            coeff, occ = (mf.mo_coeff[0], mf.mo_occ[0]) if method == "UKS" else (mf.mo_coeff, mf.mo_occ)
            phi = coeff[:, occ > 0][:, 0]
            fock = mf.get_hcore() + mf.get_veff(dm=mf.make_rdm1())
            row["alpha_1s_Eh"], row["beta_1s_Eh"] = (float(phi @ f @ phi) for f in fock)
        if method == "UKS":
            row["lowest_canonical_beta_Eh"] = float(np.min(mf.mo_energy[1]))
        else:
            td = mf.NTTDA().set(deltaS=0, nobeta=False, nstates=1)
            td.kernel()
            if not td.converged[0]:
                raise RuntimeError(f"{method} NT-TDA did not converge")
            row["lowest_excitation_eV"] = float(td.e[0] * HARTREE2EV)
    return dict(nest_version=nest.__version__, basis="cc-pVTZ", xc="PBE", methods=rows)


def print_table(data):
    print(f"{'Method':<8} {'alpha 1s/Eh':>12} {'beta 1s/Eh':>12} "
          f"{'SAO 1s/Eh':>12} {'min beta/Eh':>12} {'NT-TDA/eV':>12}")
    fields = ("alpha_1s_Eh", "beta_1s_Eh", "canonical_1s_Eh",
              "lowest_canonical_beta_Eh", "lowest_excitation_eV")
    for method, row in data["methods"].items():
        values = [f"{row[key]:12.4f}" if key in row else f"{'—':>12}" for key in fields]
        print(f"{method:<8} " + " ".join(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results/hydrogen_saoscf.json")
    args = parser.parse_args()
    lib.num_threads(2)
    data = calculate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print_table(data)


if __name__ == "__main__":
    main()

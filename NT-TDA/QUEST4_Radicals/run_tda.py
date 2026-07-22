from pathlib import Path
from pyscf import gto, symm
from pyscf.lib import logger

xcs = ["BLYP", "B3LYP", "BHandHLYP", "CAM-B3LYP", "PBE0", "TPSS"]
excluded = {"ch", "cno", "con", "nco", "no", "oh"}
special_nstates = {"allyl": 12, "beh": 10, "ch3": 10, "nitromethyl": 10}

for xc in xcs:
    out = Path("logs/tda") / xc
    out.mkdir(parents=True, exist_ok=True)
    for xyz in sorted(Path("geoms").glob("*.xyz")):
        if xyz.stem in excluded:
            continue
        mol = gto.M(atom=str(xyz), basis="aug-cc-pvtz",
                    charge=1 if xyz.stem == "co+" else 0,
                    spin=1, symmetry=True, output=str(out / f"{xyz.stem}.log"))
        mf = mol.UKS(xc=xc).run()
        logger.note(mf, "Reference symmetry = %s",
                    symm.irrep_id2name(mol.groupname, mf.get_wfnsym()))
        td = mf.TDA().set(nstates=special_nstates.get(xyz.stem, 7)).run()
        td.analyze(verbose=4)

from pathlib import Path
from pyscf import gto
from nest import sftda

xcs = ["BLYP", "B3LYP", "BHandHLYP", "CAM-B3LYP", "PBE0", "TPSS"]
excluded = {"ch", "cno", "con", "nco", "no", "oh"}
special_nstates = {"beh": 10, "ch3": 10, "nitromethyl": 10}

for xc in xcs:
    out = Path("logs/sftda") / xc
    out.mkdir(parents=True, exist_ok=True)
    for xyz in sorted(Path("geoms").glob("*.xyz")):
        if xyz.stem in excluded:
            continue
        mol = gto.M(atom=str(xyz), basis="aug-cc-pvtz",
                    charge=1 if xyz.stem == "co+" else 0,
                    spin=1, symmetry=True, output=str(out / f"{xyz.stem}.log"))
        mf = mol.UKS(xc=xc).run()
        td = sftda.SFTDA(mf).set(extype=1,
                nstates=special_nstates.get(xyz.stem, 7), collinear_samples=50).run()
        td.analyze(verbose=4)

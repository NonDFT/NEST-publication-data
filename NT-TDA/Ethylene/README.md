# Ethylene calculations

This directory contains the ethylene torsion and vertical-excitation data used
in the Ethylene subsection of the manuscript and Tables S1--S2.

All calculations use the aug-cc-pVTZ basis set. The method directories are:

- `col_TDA_SF/`: collinear spin-flip TDA calculations at the BLYP level;
- `noncol_TDA_SF/`: noncollinear spin-flip TDA calculations;
- `NT-TDA/`: noncollinear tensor TDA calculations with the reconstructed
  kernel.

For the torsional scan, `xyz/0.xyz` through `xyz/9.xyz` correspond to torsion
angles from 0 to 90 degrees in 10-degree increments. In `noncol_TDA_SF/` and
`NT-TDA/`, `xyz/10.xyz` is the equilibrium ethylene geometry used for the
additional vertical-excitation test. The collinear dataset contains only the
ten torsional geometries.

The noncollinear SF-TDA and NT-TDA calculations include BLYP, B3LYP, BHHLYP,
PBE0, CAM-B3LYP, and TPSS. The directory and PySCF identifier `bhandhlyp`
denotes BHHLYP.

Calculation scripts are named `calc.py`; molecular geometries are under
`xyz/`; raw batch output is under `logs/`; and processed energies are stored in
CSV files. `result_N.csv` corresponds to `xyz/N.xyz`. For NT-TDA,
`deltaS_-1/` and `deltaS_0/` contain the target-spin sectors generated from the
triplet ROKS reference.


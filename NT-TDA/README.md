# NT-TDA manuscript data

This directory contains the calculation inputs, outputs, geometries, and
processed results associated with the numerical tests in the manuscript.

## Directory structure

- `Ethylene/`: ethylene torsion and vertical-excitation tests reported in the
  Ethylene subsection and Tables S1--S2.
- `Fulvene/`: fulvene calculations reported in the Fulvene subsection and
  Table S3.
  - `NT-TDA/`: NT-TDA calculations with the def2-SVP and def2-TZVP basis sets.
  - `MRSF-TDDFT/`: MRSF-TDDFT reference calculations for the four selected
    geometries.
- `QUEST4_Radicals/`: QUEST#4 doublet-radical benchmark calculations and the
  processed results reported in Table S4.
- `INVEST/`: calculations for the ten INVEST benchmark molecules reported in
  Tables S5--S6.
- `Naphthoquinone_Diradicals/`: adiabatic singlet--triplet-gap calculations
  for 1,8- and 2,7-naphthoquinone.
- `Validation/`: numerical checks used in the manuscript appendices.
  - `Oxygen/`: the oxygen test of the index-permutation kernel reconstruction.
  - `Spin_Unpolarized_Kernel/`: the NO and H kernel tests of the
    spin-unpolarized reconstruction.

Most calculation directories contain some combination of:

- `xyz/` or `geoms/`: molecular geometries;
- `results/`: processed CSV results, usually grouped by functional and spin
  channel;
- `logs/`: raw program or batch-job output;
- `calc.py`, `run_*.py`: calculation scripts;
- `run.sh`, `sub_*.sh`: batch submission scripts.

The batch scripts preserve the paths used on the original computing cluster.
Those paths must be adjusted before rerunning the jobs elsewhere.

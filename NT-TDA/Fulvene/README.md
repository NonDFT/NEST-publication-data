# Fulvene calculations

This directory contains the fulvene data used in the Fulvene subsection of the
manuscript and Table S3.

The four geometries are:

| Index | Geometry |
| --- | --- |
| `0` | ground-state minimum, `(S0)min` |
| `1` | first-excited-state minimum, `(S1)min` |
| `2` | minimum-energy S0/S1 conical intersection, `MECI` |
| `3` | constrained coplanar S0/S1 conical intersection, `0deg_CI` |

`NT-TDA/` contains calculations with the def2-SVP and def2-TZVP basis sets.
For each basis set, the tested functionals are B3LYP, BHHLYP, CAM-B3LYP, and
M06-2X. The directory and PySCF identifier `bhandhlyp` denotes BHHLYP.
`result_N.csv` corresponds to `xyz/N.xyz`; the `deltaS_-1/` and `deltaS_0/`
directories contain the target-spin sectors generated from the triplet ROKS
reference.

`MRSF-TDDFT/` contains the corresponding OpenQP MRSF-TDDFT input and output
files. Its geometry directory names map to the NT-TDA indices as follows:
`S0_min` to `0`, `S1_min` to `1`, `MECI` to `2`, and `0deg_CI` to `3`.

Molecular geometries are under `xyz/`, raw batch output is under `logs/`, and
processed NT-TDA energies are under `results/`. The MRSF-TDDFT calculation
directories contain `input.inp` and `input.log` files.


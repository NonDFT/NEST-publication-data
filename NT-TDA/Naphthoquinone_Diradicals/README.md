# Naphthoquinone diradical calculations

This directory contains the NT-TDA data for the adiabatic singlet-triplet gaps
of 1,8- and 2,7-naphthoquinone reported in the Naphthoquinone Diradicals
subsection of the manuscript.

All calculations use the aug-cc-pVTZ basis set and a triplet ROKS reference.
The tested functionals are SVWN, BLYP, PBE, B3LYP, PBE0, and BHHLYP. The
directory and PySCF identifier `bhandhlyp` denotes BHHLYP.

The geometry indices are:

| Index | Geometry |
| --- | --- |
| `0` | 1,8-naphthoquinone triplet geometry |
| `1` | 1,8-naphthoquinone singlet geometry |
| `2` | 2,7-naphthoquinone triplet geometry |
| `3` | 2,7-naphthoquinone singlet geometry |

For each functional, the adiabatic gap reported in the manuscript is

```text
Delta E_ST = E(S at the singlet geometry) - E(T at the triplet geometry).
```

The two gaps are obtained from the lowest total energies in the following CSV
files:

```text
1,8-NQ: results/<functional>/deltaS_-1/result_1.csv
       - results/<functional>/deltaS_0/result_0.csv

2,7-NQ: results/<functional>/deltaS_-1/result_3.csv
       - results/<functional>/deltaS_0/result_2.csv
```

The subtraction is performed using `Total_Energy(Ha)` and converted with
`1 Ha = 27.211386245988 eV`. With this sign convention, a negative gap means a
singlet ground state and a positive gap means a triplet ground state.

`calc.py` contains the calculation settings; `xyz/` contains the four
state-specific geometries; `logs/` contains the raw batch output; and
`results/` contains ten NT-TDA roots for each functional, geometry, and
target-spin sector.

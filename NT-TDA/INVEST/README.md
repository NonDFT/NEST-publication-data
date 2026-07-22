# INVEST benchmark calculations

This directory contains the aug-cc-pVTZ calculations for the ten INVEST
benchmark molecules reported in Tables S5--S6. Coordinates are in bohr.
`result_N.csv` corresponds to `xyz/N.xyz` and molecule `N + 1` in the tables.

The reported gap is `Delta E_ST = E(S1) - E(T1)`:

- TDA: `TDA/S/result_N.csv` (S1) minus `TDA/T/result_N.csv` (T1).
- Collinear and noncollinear SF-TDA: the S1 and T1 states are roots 2 and 3;
  their assignment follows the state character and `<S^2>` in `logs/`.
- NT-TDA: root 2 of `deltaS_-1/result_N.csv` (S1) minus root 1 of
  `deltaS_0/result_N.csv` (T1).

Table S5 uses B3LYP. Table S6 applies the NT-TDA rule to all eight functionals
under `NT-TDA/results/`. The current `NT-TDA/calc.py` contains the later
SVWN/PBE batch; the other six functionals are preserved in the results and
logs. `TDDFT/` and `noncol_TDDFT_SF/` are not used in Tables S5--S6.

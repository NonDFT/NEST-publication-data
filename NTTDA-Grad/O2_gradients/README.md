# O2 bond gradients

This benchmark reproduces main-text Table 1 for O2 at 2.000 Bohr with 6-31G.
The triplet SAOSCF reference supplies the singlet, triplet and quintet
NT-TDA channels. Use public NEST v0.2.0 (commit `58fd711`) and PySCF 2.13.1.

Each finite difference varies the bond length by plus and minus the specified
step while holding the bond midpoint and central level-5 quadrature grid fixed.
The derivative is that of the total state energy, including the reference
energy. The analytic derivative is projected onto the same bond stretch.
Components of a degenerate term are averaged, and the displaced subspace is
matched by orbital-overlap alignment. Table 1 uses the finer step, 0.0005
Bohr, and reports analytic minus finite difference in Eh/Bohr.

A grouping tolerance of 0.000001 Eh keeps the slightly split TPSS
singlet Delta components together. The script checks the root membership of
the reported terms and uses SVWN triplet roots 5/6 for the Delta term.

```sh
python calc.py --output results
python analyze.py
```

Use `--overwrite` to replace existing calculation JSONs and `--threads` to set
the PySCF thread count. By default `analyze.py` prints Table 1 from the archived
`results/table1_oxygen.csv`; if run after `calc.py` (when per-functional JSONs
exist in `--input`), it regenerates `results/table1_oxygen.csv` from them.

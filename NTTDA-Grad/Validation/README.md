# Hydrogen and odd-electron validation

`hydrogen_saoscf.py` reproduces Appendix B Table 13 and the accompanying
excitation energies for H at PBE/cc-pVTZ. For ROKS and UKS, both spin Fock
expectations use the occupied spin-up orbital. The UKS canonical spin-down
minimum and the SAOSCF canonical 1s energy are listed separately.

`odd_electron_fd.py` reproduces the three directional checks in SI Section S1,
Table S1. The SI Table S2 formaldehyde coordinates and displacements are in
`directional_inputs.json`, together with both nitrogen cases.

The calculation uses B3LYP doublet SAOSCF and 12 spin-conserving roots with
`nobeta=False`. PySCF symmetry is enabled to identify the central state by
irrep and ordinal. PySCF's formaldehyde `B1` corresponds to the paper's
`B2` under the stated axis convention. The displaced states are tracked by
orbital-aligned amplitude overlap. The central level-5 grid is held fixed at
both displacements, and the Cartesian analytic gradient is projected onto the
dimensionless unit direction. A step of 0.0002 Bohr gives results in Eh/Bohr.

Use public NEST v0.2.0 (commit `58fd711`) and PySCF 2.13.1. From this directory:

```sh
python hydrogen_saoscf.py
python odd_electron_fd.py
python analyze.py
```

Use `--cases ch2o_1b2` to run a subset, and `--output PATH` to redirect either
calculation's JSON. The analysis reads both default JSON paths under `results/`.

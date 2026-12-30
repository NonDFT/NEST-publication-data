# Doublet states of N2+ and CH2O+

This directory reproduces main-text Table 3 and SI Table S5: optimized doublet
geometries and adiabatic electronic excitation energies ($T_e$, excluding ZPE)
for $\mathrm{N_2^+}$ ($1\,{}^2\Sigma_g^+$, $2\,{}^2\Sigma_u^+$) and
$\mathrm{CH_2O^+}$ ($1\,{}^2B_1$, $1\,{}^2B_2$, $1\,{}^2A_1$, $2\,{}^2B_2$,
constrained to $C_{2v}$ symmetry) at the B3LYP/aug-cc-pVTZ level with a level-5
quadrature grid.

All six states are computed in the spin-conserving ($\Delta S = 0$,
`nobeta=False`) NT-TDA sector from a doublet SAOSCF reference (`charge=1`,
`spin=1`). Because $\mathrm{CH_2O^+}$ lies in the $yz$ plane with the C--O
bond along $+z$, PySCF's $B_1$ and $B_2$ irrep labels are swapped relative to
the manuscript and Wang et al. convention (`1^2B1` -> PySCF `B2`; `1^2B2` and
`2^2B2` -> PySCF `B1`).

## Files

- `geometry/initial/`: starting geometries taken from the Wang et al. (2020)
  X-TDDFT/B3LYP values.
- `geometry/optimized/`: final optimized geometries (SI Table S5).
- `results/doublet_energies.json`: converged total energies and gradient norms
  used for Table 3.
- `optimize.py`: standalone optimization / endpoint check script using public
  NEST v0.2.0 (`58fd711`) and PySCF 2.13.1.
- `analyze.py`: measures geometries, computes $T_e$ and MAEs relative to
  ic-MRCISD+Q, and writes `results/table3_doublets.csv`.

## Usage

```sh
python analyze.py
python optimize.py --state n2_ground --check-only \
  --input geometry/optimized/n2_ground_b3lyp.xyz
python optimize.py --state ch2o_1B2
```

## Reference benchmarks

Reference ic-MRCISD+Q, U-TDDFT (UKS), and X-TDDFT (ROKS) values are taken from
Wang et al., *J. Chem. Phys.* **2020**, *153*, 164109 (Tables I--VI).

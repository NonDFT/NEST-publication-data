# Seven S0/S1 minimum-energy conical intersections

This directory reproduces main-text Table 5 and SI Section S2.1 / Table S7 for
seven $S_0/S_1$ conical intersections across ethylene, methyliminium,
*trans*-PSB3, and styrene using BH&HLYP, B3LYP, and TPSS with the 6-31+G**
basis set and a level-2 quadrature grid.

Both singlet states are obtained in the spin-lowering ($\Delta S = -1$) sector
from a common triplet SAOSCF reference. Each MECI is located by minimizing the
penalty function of Levine et al. ($F_\sigma = \frac{1}{2}(E_0+E_1) + \sigma
d^2/(d+\alpha)$, $\alpha = 0.02~E_{\mathrm{h}}$) with $\sigma$ stepped through
5, 10, 20, and 40 as needed until $d \le 3.6\times 10^{-4}~E_{\mathrm{h}}$ and
$\max|\nabla F_\sigma| \le 5\times 10^{-4}~E_{\mathrm{h}}/a_0$. Intersection
energies $\Delta E_{\mathrm{CI}} = \frac{1}{2}(E_0+E_1)_{\mathrm{CI}} -
E_0(\bm R_{\mathrm{FC}})$ are measured relative to the NT-TDA $S_0$ minimum
optimized at the same level of theory.

## Files

- `geometry/reference_mrcisd/`: MRCISD/6-31+G** reference geometries used both
  as starting points and for all-atom RMSD comparisons.
- `geometry/fc_optimized/`: 12 optimized NT-TDA $S_0$ Franck--Condon minima
  (SI Table S7).
- `geometry/meci_optimized/`: 21 optimized NT-TDA $S_0/S_1$ intersections
  (SI Table S7).
- `results/fc_references.csv`, `results/intersections.csv`: archived energies,
  gaps, penalty weights, and gradient norms.
- `optimize_fc.py`, `optimize_meci.py`: standalone scripts using public NEST
  v0.2.0 (`58fd711`) and PySCF 2.13.1.
- `analyze.py`: recomputes all 21 RMSDs (rigid translation + proper rotation),
  $\Delta E_{\mathrm{CI}}$, and MAEs, and writes `results/table5_meci.csv`.

## Usage

```sh
python analyze.py
python optimize_meci.py --structure ethylene_tw_pyr --xc BHANDHLYP --sigma 10 \
  --input geometry/meci_optimized/ethylene_tw_pyr_bhandhlyp.xyz --check-only
python optimize_fc.py --molecule ethylene --xc BHANDHLYP \
  --input geometry/fc_optimized/ethylene_BHANDHLYP.xyz --check-only
```

## Reference benchmarks

MRCISD/6-31+G** reference geometries and relative energies are from Nikiforov
et al., *J. Chem. Phys.* **2014**, *141*, 124122 (Table I); see also Lee et al.,
*J. Chem. Theory Comput.* **2019**, *15*, 6832.

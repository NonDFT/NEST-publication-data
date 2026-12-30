# N2+ doublet and quartet minima

This directory reproduces main-text Table 4 and SI Table S6: equilibrium N--N
bond lengths of the ground doublet ($X\,{}^2\Sigma_g^+$, $\Delta S = 0$) and
lowest quartet ($a\,{}^4\Sigma_u^+$, $\Delta S = +1$) of $\mathrm{N_2^+}$, and
the adiabatic excitation energy $T_e = E_Q(r_Q) - E_D(r_D)$ (excluding ZPE)
across seven functionals (BLYP, PBE, TPSS, B3LYP, PBE0, BH&HLYP, CAM-B3LYP)
with aug-cc-pVTZ and a level-5 quadrature grid.

Both states use a doublet SAOSCF reference (`charge=1`, `spin=1`). For the
quartet calculations, the $X\,{}^2\Sigma_g^+$ reference orbital occupations
(`A1g`: 2 closed + 1 open, `A1u`: 2 closed, `E1ux`/`E1uy`: 1 closed each) are
preserved under $D_{\infty h}$ symmetry as the N--N bond stretches, and the
$a\,{}^4\Sigma_u^+$ state is identified by spatial symmetry operations and
tracked via orbital-aligned amplitude overlaps.

## Files

- `geometry/optimized/`: all 14 optimized XYZ structures (7 doublets and 7
  quartets, SI Table S6).
- `results/quartet.csv`: archived equilibrium distances, total energies, and
  $T_e$ values for all seven functionals.
- `calc.py`: standalone calculation script using public NEST v0.2.0 (`58fd711`)
  and PySCF 2.13.1.
- `analyze.py`: verifies XYZ geometries against `results/quartet.csv`, prints
  Table 4, and writes `results/table4_n2_quartet.csv`.

## Usage

```sh
python analyze.py
python calc.py --xc B3LYP --check-only
python calc.py --xc B3LYP --state both
```

## Reference benchmark

The ic-MRCISD+Q/aug-cc-pCV5Z-DK reference ($r_D = 1.1169$ Å, $r_Q = 1.3498$ Å,
$T_e = 39\,380.57~\mathrm{cm}^{-1} = 4.883$ eV) is taken from Table 1 of
Qin et al., *J. Quant. Spectrosc. Radiat. Transfer* **2021**, *260*, 107462.

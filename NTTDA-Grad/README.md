# Analytic Gradients for Noncollinear Tensor TDA (`NTTDA-Grad`)

Reproducibility data, molecular geometries, calculation scripts, and analysis
scripts for:

> Y. Jing, Y. Yu, T. Wang, and Y. Xiao, *Analytic Gradients for Noncollinear
> Tensor TDA* (2026).

All scripts target the public **NEST v0.2.0** release (commit `58fd711`,
<https://github.com/NonDFT/NEST>) together with PySCF 2.13.1, NumPy, and SciPy.
Every benchmark directory is self-contained: readers can immediately reproduce
all published tables from the archived outputs via `analyze.py`, or rerun any
calculation from the provided inputs and scripts.

## Directory Map

| Directory | Manuscript & SI Correspondence | Main Scripts |
|---|---|---|
| [`O2_gradients/`](O2_gradients/) | Table 1 ($\mathrm{O_2}$ analytic vs. finite-difference bond gradients across $\Delta S = -1, 0, +1$) | `calc.py`, `analyze.py` |
| [`Butadiene/`](Butadiene/) | Table 2, SI Table S4 ($s$-*trans*-1,3-butadiene $1\,{}^1A_g$ and $2\,{}^1A_g$ BLA) | `optimize.py`, `analyze.py` |
| [`Doublets/`](Doublets/) | Table 3, SI Table S5 ($\mathrm{N_2^+}$ and $\mathrm{CH_2O^+}$ doublet geometries and $T_e$) | `optimize.py`, `analyze.py` |
| [`N2_quartet/`](N2_quartet/) | Table 4, SI Table S6 ($\mathrm{N_2^+}$ $X\,{}^2\Sigma_g^+$ and $a\,{}^4\Sigma_u^+$ minima and $T_e$) | `calc.py`, `analyze.py` |
| [`MECI/`](MECI/) | Table 5, Figure 2, SI Section S2.1 & Table S7 (seven $S_0/S_1$ MECIs and FC minima) | `optimize_fc.py`, `optimize_meci.py`, `analyze.py` |
| [`Fulvene/`](Fulvene/) | Tables 6--7, Figures 3--4, SI Sections S2.2, S3 & Tables S8--S9 (minima, planar/twisted CIs, branching-plane PES) | `optimize_minima.py`, `optimize_ci.py`, `analyze.py`, `branching_plane/` |
| [`MECP/`](MECP/) | Tables 8--9, Figures 5--6, SI Section S4, Table S3 & Tables S10--S11 ($\mathrm{CH_2O}$ $S_0/T_1$ and $\mathrm{CH_2O^+}$ $D/Q$ crossings) | `optimize_ground.py`, `optimize_mecp.py`, `check_curvature.py`, `analyze.py` |
| [`Validation/`](Validation/) | Appendix B (Table 13, H atom SAOSCF vs. ROKS/UKS) & SI Section S1 (Tables S1--S2, odd-electron directional FD tests) | `hydrogen_saoscf.py`, `odd_electron_fd.py`, `analyze.py` |

## Software Requirements

- Python >= 3.10 (reference runs used Python 3.10.20)
- `nest` v0.2.0 (`58fd711`)
- `pyscf` >= 2.13.0 (reference runs used 2.13.1)
- `numpy`, `scipy`

## Notes

- Energies are in Hartree ($E_{\mathrm{h}}$) unless marked eV or meV; Cartesian
  coordinates in `.xyz` files are in Ångström (Å).
- Third-party literature benchmarks used for comparison in Tables 2--8 are
  explicitly cited in each directory's `README.md` and `analyze.py`.

# Minimum-energy crossing points between states of different spin

This directory reproduces main-text Tables 8--9, Figures 5--6, and SI Section
S4 (Table S3) and Tables S10--S11 at the NT-TDA/cc-pVTZ level with a level-4
quadrature grid across six functionals (PBE, TPSS, B3LYP, PBE0, BH&HLYP,
CAM-B3LYP):

- **Neutral $\mathrm{CH_2O}$ ($S_0/T_1$ crossing in the HCOH region)**:
  $\Delta S = -1$ ($S_0$) and $\Delta S = 0$ ($T_1$) from a common triplet
  SAOSCF reference (`charge=0`, `spin=2`).
- **Cation $\mathrm{CH_2O^+}$ ($D/Q$ crossing)**: $\Delta S = 0$ (doublet) and
  $\Delta S = +1$ (quartet) from a common doublet SAOSCF reference
  (`charge=1`, `spin=1`).

Each MECP is located by minimizing the mean energy subject to $E_A = E_B$ via
SLSQP over all six internal coordinates, and verified against both first-order
seam stationarity ($|E_A - E_B| < 10^{-7}~E_{\mathrm{h}}$, $\|\bm G_{\mathrm{seam}}\|_2
< 10^{-4}~E_{\mathrm{h}}/\text{\AA}$) and positive definiteness of the 5D
projected Lagrangian Hessian evaluated with atom-centered quadrature grids.

## Files

- `geometry/ground_optimized/`: 12 optimized ground-state minima ($\mathrm{CH_2O}$
  $S_0$ and $\mathrm{CH_2O^+}$ $D_0$, SI Tables S10--S11).
- `geometry/mecp_optimized/`: 12 optimized spin-crossing structures (SI Tables
  S10--S11).
- `results/ground_references.csv`, `results/spin-crossings.csv`,
  `results/seam-checks.csv`: archived energies and curvature diagnostics
  (level-4 atom-centered rows supply Tables 8--9 and SI Table S3; fixed-grid
  and level-5 controls are also recorded in `seam-checks.csv`).
- `optimize_ground.py`, `optimize_mecp.py`, `check_curvature.py`: standalone
  scripts using public NEST v0.2.0 (`58fd711`) and PySCF 2.13.1.
- `analyze.py`: reproduces Tables 8--9 and SI Table S3 from the archived XYZs
  and `results/seam-checks.csv` (pass `--seam-dir` to parse fresh
  `check_curvature.py` JSON outputs).

## Usage

```sh
python analyze.py
python optimize_mecp.py --system CH2O --xc B3LYP --check-only
python check_curvature.py --system CH2O --xc B3LYP --grid 4
```

## Reference benchmarks

Table 8 MRCI+Q/aug-cc-pVTZ and EOM-CCSD(dT)/cc-pVTZ reference geometries for
the twisted *trans*-HCOH $S_0/T_1$ crossing are from Shepler et al.,
*J. Phys. Chem. A* **2008**, *112*, 13267.

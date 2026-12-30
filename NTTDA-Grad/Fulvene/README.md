# Fulvene minima, conical intersections, and local branching-plane topology

This directory reproduces main-text Tables 6--7, Figure 4, and SI Sections
S2.2, S3, and Tables S8--S9 for fulvene at the NT-TDA/def2-SVP level using
public NEST v0.2.0 (`58fd711`) and PySCF 2.13.1.

## Structure

- `geometry/reference_mscaspt2/`: MS-CASPT2(6,6)/def2-SVP reference geometries
  (Huang et al. 2025) for the FC minimum, planar CI, and twisted free CI.
- `geometry/optimized/`: 24 optimized NT-TDA/def2-SVP structures (6 functionals
  $\times$ $S_0$ minimum, $S_1$ minimum, free CI, planar constrained CI; SI
  Tables S8--S9).
- `results/fulvene.csv`, `results/fulvene_minima.csv`: archived level-5 total
  energies, gaps, and gradient norms for Tables 6--7.
- `optimize_minima.py`: standalone optimization / endpoint check script for
  $S_0$ and $S_1$ minima (includes Tight DIIS with B3LYP fixed-occupation
  fallback for pure functionals PBE and TPSS).
- `optimize_ci.py`: standalone penalty-function optimizer for the free CI and
  the planar CI constrained to $|\angle(\mathrm{C2{-}C1{-}C6{-}H8})| = 180^\circ$.
- `analyze.py`: reproduces Tables 6 and 7 and writes CSV summaries under
  `results/`.
- `branching_plane/`: self-contained workflow and archived data (`axes.csv`,
  `fulvene_fd.csv`, `grid.csv`) for Figure 4 and SI Section S3.

## Usage

```sh
python analyze.py
python optimize_minima.py --xc B3LYP --state s0 --grid 5 \
  --input geometry/optimized/b3lyp_s0.xyz --check-only
python optimize_ci.py --xc BHANDHLYP --kind ci_free --sigma 100 \
  --input geometry/optimized/bhhlyp_ci_free.xyz --check-only
```

For Figure 4 (branching-plane potential energy surfaces), see
`branching_plane/README.md`.

## Reference benchmarks

- MS-CASPT2(6,6)/def2-SVP geometries (Table 6): Huang et al., *J. Chem. Theory
  Comput.* **2025**, *21*, 5652.
- XMS-CASPT2(6,6)/ANO-L-DZ relative energies (Table 7): Segarra-Martí &
  Bearpark, *J. Chem. Theory Comput.* **2026**.

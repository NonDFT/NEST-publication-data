# Local branching-plane PES around the fulvene twisted MECI

This directory reproduces main-text Figure 4 and SI Section S3 at the
NT-TDA/BH&HLYP/def2-SVP level with a level-3 quadrature grid, centered at the
optimized twisted MECI (`../geometry/optimized/bhhlyp_ci_free.xyz`).

## Branching-plane definition

- First axis ($\bm e_x$): normalized analytic gradient difference
  $\bm g = \nabla E_{S_1} - \nabla E_{S_0}$.
- Second axis ($\bm e_y$): component of the nonadiabatic coupling vector
  $\bm d_{01}$ perpendicular to $\bm e_x$, normalized with its largest
  component chosen positive. $\bm d_{01}$ is evaluated by central finite
  differences of phase-aligned singlet overlaps at $h = 10^{-5}$ and
  $5\times 10^{-6}~a_0$ (using the fixed central level-3 grid) followed by
  Richardson extrapolation, $(4\bm d(5\times 10^{-6}) - \bm d(10^{-5}))/3$.
- Surface scan: direct NT-TDA energies evaluated at all $11\times 11$ points
  $(\Delta x, \Delta y) \in [-0.025, 0.025]^2~a_0$ in steps of $0.005~a_0$,
  regenerating the level-3 grid at each geometry.

## Files

- `results/axes.csv`: origin coordinates, branching-plane unit vectors
  (`e1`, `e2`), analytic gradients, and extrapolated couplings.
- `results/fulvene_fd.csv`: all 72 displacement pairs (36 coordinates $\times$
  2 step sizes) with energies, phase-aligned overlaps, and FD couplings.
- `results/grid.csv`: all 121 directly evaluated $(S_0, S_1)$ energy pairs.
- `calc_plane.py`: self-contained public NEST v0.2.0 script (pure-NumPy
  spin-adapted overlap implementation; no unpublished modules or C extensions).

## Usage

```sh
python calc_plane.py check-overlap
python calc_plane.py center
python calc_plane.py fd-coord --coord-index 0
python calc_plane.py grid-point --grid-i 5 --grid-j 5
```

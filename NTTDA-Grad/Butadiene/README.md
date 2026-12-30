# s-trans-1,3-butadiene singlet minima

Main-text Table 2 reports the C–C distances and bond-length alternation (BLA)
for the two singlet Ag minima. BLA is the central bond length minus the average
terminal bond length. The four XYZ files in `geometry/optimized/` are the
archived SI Table S4 structures in angstrom. The two starting structures in
`geometry/initial/` come from the Park (2021) geometry inputs.

The calculation uses public NEST v0.2.0 (commit `58fd711`), PySCF 2.13.1 and
SciPy. The triplet SAOSCF reference uses 6-311G** and a level-2 grid. The
spin-lowering sector supplies eight roots. State symmetry is assigned from
the direct product of the reference irrep and the orbital excitation irrep.
The first or second Ag root defines the target at each geometry. BFGS
uses the analytic gradient projected onto the two planar coordinates of each
of the five inversion-related atom pairs.

```sh
python optimize.py --state 2Ag --xc pbe0
python optimize.py --state 2Ag --xc pbe0 --check-only \
  --input geometry/optimized/butadiene_2Ag_pbe0.xyz
python analyze.py
```

Endpoint checks evaluate the input geometry directly and record the energies,
root assignments and full Cartesian analytic gradient. The default
optimization outputs carry an `_optimization` suffix and include a JSON
summary and an XYZ on success. Use `--output` to choose the JSON path. The
analysis measures the archived XYZs, prints optional endpoint gradient norms,
and writes `results/table2_butadiene.csv`.

The CASPT2 comparisons are from Page & Olivucci, J. Comput. Chem. 2003, 24, 298
and Boggio-Pasqua et al., J. Phys. Chem. A 2004, 108, 7035. KS, TDA and DTDA
values use PBE0/6-311++G** and come from Table IV of Mazur et al.,
J. Chem. Theory Comput. 2011, 7, 1348.

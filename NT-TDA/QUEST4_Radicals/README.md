# QUEST4 Radicals

All calculations use the aug-cc-pVTZ basis set with BLYP, B3LYP, BHHLYP,
CAM-B3LYP, PBE0, and TPSS. `BHandHLYP` in paths and scripts denotes BHHLYP.
CH, CON, NCO, CNO, NO, and OH are excluded because their doublet references
exhibit symmetry breaking; the remaining 18 radicals are analyzed.

## Files

- `geoms/`: Molecular geometries in XYZ format.
- `run_tda.py`: UKS/TDA calculations.
- `run_sftda.py`: UKS noncollinear spin-flip TDA calculations.
- `run_nttda.py`: ROKS NT-TDA calculations.
- `logs/`: Raw calculation outputs, organized by method and functional.
- `compare_results.py`: Extracts excitation energies and assigns states.
- `comparison.csv`: Excitation energies, reference values, and state-by-state
  errors.
- `error_summary.csv`: MSE, MAE, and RMSE for each method and functional.

## Energy Extraction

For TDA, the printed excitation energies are used directly. The final-state
symmetry is obtained from the direct product of the reference-state symmetry
and the printed transition symmetry.

For SF-TDA and NT-TDA, the first printed root represents the ground state.
Excitation energies are therefore calculated as

\[
E_{\mathrm{exc},i}=E_i-E_1.
\]

Linear-molecule multidimensional states are identified from degenerate root
pairs. For CH3, the D3h states are assigned through the C2v subgroup. States
with the same symmetry are assigned in increasing energy order.

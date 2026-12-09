# Digital Chaotic Maps

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24992369.svg)](https://doi.org/10.5281/zenodo.24992369)
Computational reproducibility package for **Finite-State Dynamics and Attractor Accessibility of Digital Chaotic Maps under Quantization and Parameter Variation**.

**Author:** Bahar Milani — Bandırma Onyedi Eylül University, Türkiye. [ORCID](https://orcid.org/0000-0002-5295-4215).

## Highlights

- Complete state enumeration through 22 bits for selected configurations.
- Nested 31-, 63- and 127-point skew-tent grids; 16-bit maxima: 1,550, 3,527 and 5,240.
- Endpoint redirection, seed-weighted basin accessibility and degree-conditioned structural references.
- 63,500 distinct grid-reference evaluations in the nested design; archived matrices are provided.

These are structural results, not evidence of cryptographic security.

## Quick start (Windows Command Prompt)

Use Python 3.13 in a fresh environment for the alternative environment tested with this package. The original reported Windows pins remain in `requirements.txt`.

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements-tested.txt
python check_integrity.py
python -m unittest discover -s tests -v
python verify_reference_matrices.py
```

Run from the repository root. Use a separate copy for reproduction because original scripts overwrite files in `results/` and the reference verification script writes a summary to its selected source directory. The integrity manifest covers original Python files and archived raw/result CSVs, excluding the regenerated verification summary. Run integrity checks before experiments.

To regenerate deterministic outputs using archived grid matrices: `python run_all.py --skip-refs`. To generate all experiments from scratch: `python run_all.py`. To regenerate the reference figure: `python verify_reference_matrices.py --figure`. To create independent data-based renderings of Figures 1–7: `python plot_figures.py` (not pixel-identical manuscript figures).

## Repository layout

Original scientific modules and experiment scripts remain at the root to preserve imports. `archived_reference/` contains archived inputs; `results/` contains supplied results; `tests/` contains independent small-state checks; `docs/` contains original documentation and release notes. Figure 8 is supplied in PDF and PNG.

## Citation and reuse

See `CITATION.cff` for author and version metadata. Cite the version-specific Zenodo DOI when it becomes available; no DOI has yet been assigned in this package. Repository: https://github.com/BaharMilani/Digital-Chaotic-Maps.

## License

Python source code is licensed under the [MIT License](LICENSE). Author-owned research data, figures and documentation are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), instead of MIT. See [LICENSE-DATA.md](LICENSE-DATA.md) for scope, exclusions and attribution guidance. The manuscript itself is not covered by these grants.

## Original experimental documentation


**Finite-State Dynamics and Attractor Accessibility of Digital Chaotic Maps under Quantization and Parameter Variation** — Bahar Milani

## Reproduction

The scripts use exact integer transitions and complete enumeration; seed probabilities are uniform. Numba accelerates the peeling algorithm without changing the recurrences. Install the packages reported for the successful Windows run, preferably in a virtual environment with Python 3.15.2:

```powershell
python -m pip install -r requirements.txt
python run_all.py
```

This computes all experiments from scratch, including 63,500 distinct grid-reference graphs and 2,500 configuration-level reference graphs. The 127-point grid reuses all 63 even-numerator columns from the 63-point experiment and evaluates only 64 additional peaks. Grid permutations are peak-major, replicate-minor, using PCG64 seeds 20261126 and 20261127 (odd columns); configuration seeds are 20261201 through 20261205 in the order in Table 8. The randomized mapping permutes destination vectors and preserves their labeled in-degree sequence, not the zero fixed point or geometric locality.

The author's reported reproduction environment was Windows, Intel Core i7-6700HQ @ 2.60 GHz, 25,660,231,680 bytes reported physical RAM (~23.9 GiB), Python 3.15.2, NumPy 2.5.4, Numba 0.68.1, llvmlite 0.50.0. The full run took 5.4 minutes. Times are illustrative single runs, not controlled benchmarks. The added endpoint verification is a separate small check. If the exact version pins are unavailable on a platform, use a mutually compatible environment and record the versions; verify numeric results.

## Provenance and validation

- `archived_reference/` contains the reference matrices and baseline/cycle records copied from the earlier `Computational_Supplement_R7_R16.zip`. The matrix header for the 127-point grid was added to identify peak columns. Numeric entries are unchanged. These are archived raw data, not files from the author's most recent Windows run. Their independently recalculated summaries match the latest reported console values (63: mean 3090.824, count 109, rank 110/501; 127: mean 4824.802, count 134, rank 135/501).
- `results/` is generated by the scripts. In this package, deterministic summaries, endpoint checks and the 2,500 configuration-level reference graphs were locally regenerated; grid-level summaries use the archived matrices when explicitly requested. Local timings do not replace the author's reported Windows timings. A fresh default `run_all.py` overwrites outputs with new computations. The author's latest raw CSVs were not supplied during this revision.
- For a quick audit without rerunning the expensive reference experiments, run `python run_all.py --skip-refs` (explicitly reuses archived grid matrices and skips configuration-level reference simulation). For the grids alone use `python run_grids.py --reuse-archived-grid`.
- `python verify_reference_matrices.py` validates shapes, shared columns, nesting, and recomputes ranks, counts and intervals from the archived matrices. To check a newly generated run use `python verify_reference_matrices.py --source results`. Add `--figure` to regenerate Figure 8 (requires Matplotlib >=3.7). Figure8.png and Figure8.pdf are supplied; the manuscript uses the archived data.
- `python run_endpoint_verification.py` independently traverses predecessors, enumerates both endpoint graphs, and compares the predicted and observed zero-basin sizes and exact period changes multiplied by M. All five configurations must agree. `baseline_cycles.csv` reports the basin sizes and binary periods needed to audit the baseline binary statistics.

## Manuscript table mapping

Existing filenames are retained for backward compatibility. The manuscript now has a new Table 4; subsequent table numbers have shifted by one.

| Current table | Output(s) |
|---|---|
| 2 | baseline_table2.csv |
| 3 | baseline_table3.csv |
| 4 | endpoint_corollary_verification.csv |
| 5 | sweep_top8_16bit.csv |
| 6 | sweep_period_extrema.csv |
| 7 | sweep_complementary.csv |
| 8 | ref_table7.csv; ref_replicates.csv |
| 9 | baseline_table8.csv; baseline_cycles.csv |
| 10 | rounding_table9.csv |
| 11 | grid_top5_63pt.csv |
| 12 | highprec_table11.csv |
| 13 | grid_table12.csv |

Additional outputs: baseline_endpoint.csv, sweep_full_grid.csv, grid_63pt.csv, grid_127pt.csv, grid_nested_maxima.csv, grid_ref_63pt.csv, grid_ref_127pt.csv, grid_ref_summary.csv and full grid_ref_matrix_63.csv and grid_ref_matrix_127.csv. Matrix rows are 500 replicates, columns are peaks in ascending order. `archived_reference/references.csv` contains configuration-level raw maxima, largest basin, cyclic-state count and mean depth from the earlier experiment. All paths above refer to `results/` unless otherwise stated.

## Definitions

M = 2^b; states are 0 through M−1. Integer raw maps: logistic floor(4k(M−k)/M); symmetric tent 2 min(k,M−k); skew tent floor(kM/P) for k≤P, floor((M−k)M/(M−P)) otherwise. Saturation clamps M to M−1; wrapping maps M to zero. Half-up quantization is floor((2a+d)/(2d)). Basin weights include cyclic and transient states. Constant output counts sum basin sizes for cycles with fundamental output period one. All integer intermediates fit int64 for the tested bit widths. The peeling algorithm computes in-degrees, removes zero-in-degree states, labels cycles, propagates labels and depths in reverse order, then counts basins in a single state scan (O(M) time and storage per graph). Extractor calculations and randomized ensembles are additional work.

## Author confirmations before submission

Corresponding-author email, ORCID, funding, conflicts of interest, and any required AI-assisted editing disclosure must be supplied or confirmed by the author. Do not assert unconfirmed declarations. Attach this archive to the journal submission if the manuscript's supplementary-material statement is retained.

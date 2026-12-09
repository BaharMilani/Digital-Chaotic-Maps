# Release preparation validation
Python 3.13.5, NumPy 2.3.5, Numba 0.65.1, llvmlite 0.47.0, Matplotlib 3.10.8 were available in the preparation environment. No fresh dependency installation was performed.
- Original Python scripts and scientific CSVs compared byte-for-byte with the supplied ZIP (excluding the derived verification summary).
- SHA-256 manifest passed.
- Two small-state unittest methods passed, covering exact orbit enumeration, endpoint identity, mean-period change and symmetric tent structure.
- Archived nested reference matrices validated: upper-tail ranks 110/501 and 135/501.
- Independent data-based Figures 1–7 generated.
- The complete randomized experiment suite was not rerun during this preparation.

"""
run_all.py
----------
Master script: runs all experiments in the order presented in the paper
and reports total wall time.

Reported full reproduction on Windows, Intel Core i7-6700HQ,
Python 3.15.2, NumPy 2.5.4 and Numba 0.68.1: approximately 5.4 min.
Actual runtime depends on hardware and software; Numba is strongly recommended.

Run individual scripts to reproduce subsets of results.

Usage
-----
    python run_all.py [--skip-refs] [--skip-highprec]

Flags
-----
  --skip-refs      Skip configuration-level references and reuse archived grid matrices
  --skip-highprec  Skip b=20 and b=22 experiments
"""

import sys
import time
import importlib

SCRIPTS = [
    ("run_baseline",   "Tables 2, 3, 9  — baseline attractor metrics"),
    ("run_endpoint_verification", "Table 4         — endpoint identity and corollary"),
    ("run_sweep",      "Tables 5, 6, 7  — skew-tent parameter sweep"),
    ("run_rounding",   "Table 10         — quantization-rule sensitivity"),
    ("run_grids",      "Tables 11, 13   — nested grids + grid-level refs"),
    ("run_references", "Table 8         — config-level references"),
    ("run_highprec",   "Table 12        — b=20 and b=22 results"),
]

SKIP_REFS     = "--skip-refs"     in sys.argv
SKIP_HIGHPREC = "--skip-highprec" in sys.argv

t_total = time.perf_counter()

for module_name, description in SCRIPTS:
    if SKIP_REFS and module_name == "run_references":
        print(f"\n[SKIPPED] {module_name}: {description}")
        continue
    if SKIP_HIGHPREC and module_name == "run_highprec":
        print(f"\n[SKIPPED] {module_name}: {description}")
        continue

    print(f"\n{'='*65}")
    print(f"Running: {module_name}")
    print(f"         {description}")
    print(f"{'='*65}")

    t0 = time.perf_counter()
    try:
        mod = importlib.import_module(module_name)
    except SystemExit:
        raise
    except Exception as e:
        print(f"  ERROR in {module_name}: {e}")
        raise
    elapsed = time.perf_counter() - t0
    print(f"\n  [{module_name}] completed in {elapsed:.1f} s")

total_elapsed = time.perf_counter() - t_total
print(f"\n{'='*65}")
print(f"All experiments completed in {total_elapsed/60:.1f} min")
print(f"Results saved in: ./results/")
print(f"{'='*65}")

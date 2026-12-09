"""
run_baseline.py
---------------
Baseline experiments: Tables 2, 3, and 9.

Covers logistic, symmetric tent, and skew-tent (p = 3/8) maps
under saturation and modular-wrapping endpoint conventions
at b = 8, 12, and 16 bits.

Outputs
-------
results/baseline_table2.csv   — maximum and dominant cycles, basin fractions
results/baseline_table3.csv   — mean period, longest-cycle probability,
                                cyclic states, mean and max transient depths
results/baseline_table8.csv   — seed-weighted binary output period diagnostics
results/baseline_endpoint.csv — saturation vs. wrapping comparison (all maps)
"""

import os, csv, time
import numpy as np

from maps    import build_logistic, build_symmetric_tent, build_skew_tent
from graph_fast import decompose, warmup

warmup()  # JIT warm-up
from metrics import (basin_metrics, transient_metrics,
                     binary_output_periods, weighted_binary_metrics)

os.makedirs("results", exist_ok=True)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BIT_WIDTHS   = [8, 12, 16]
BASELINE_P38 = None   # peak position computed per bit width below

CONFIGS = [
    ("Logistic",        "logistic"),
    ("Symmetric tent",  "symtent"),
    ("Skew-tent p=3/8", "skewtent_3_8"),
]

ENDPOINTS = ["sat", "wrap"]


def build_map(name: str, b: int, endpoint: str) -> np.ndarray:
    M = 1 << b
    if name == "logistic":
        return build_logistic(b, endpoint=endpoint)
    elif name == "symtent":
        return build_symmetric_tent(b, endpoint=endpoint)
    elif name == "skewtent_3_8":
        P = (3 * M) // 8          # p = 3/8 on the dyadic grid (j=12, d=32)
        return build_skew_tent(b, P, endpoint=endpoint)
    else:
        raise ValueError(name)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

rows_t2  = []   # Table 2
rows_t3  = []   # Table 3
rows_t8  = []   # Table 9
rows_ep  = []   # Endpoint comparison
rows_cycles = []

header_t2 = ["bits", "map", "endpoint",
              "lambda_max", "lambda_dom", "C_max_pct",
              "N_eff", "n_cycles"]
header_t3 = ["bits", "map", "endpoint",
              "lambda_bar", "pi_long_pct", "cyclic_states",
              "mean_transient", "max_transient"]
header_t8 = ["bits", "map",
              "msb_const", "lsb_const",
              "msb_shorter_pct", "lsb_shorter_pct",
              "mean_msb_period", "mean_lsb_period"]
header_ep = ["bits", "map", "endpoint",
              "lambda_max", "C_max_pct", "pi_long_pct",
              "zero_basin_size"]

print("=" * 60)
print("Baseline experiments  (Tables 2, 3, 9)")
print("=" * 60)

for b in BIT_WIDTHS:
    M = 1 << b
    for label, name in CONFIGS:
        for ep in ENDPOINTS:
            t0 = time.perf_counter()
            F  = build_map(name, b, ep)
            lbl, dep, cl, bs = decompose(F)
            elapsed = time.perf_counter() - t0

            bm = basin_metrics(cl, bs, M)
            tm = transient_metrics(dep)

            # zero-basin size (state 0 basin)
            zero_basin = int(bs[int(lbl[0])])

            print(f"  b={b:2d}  {label:22s}  {ep:4s}  "
                  f"λmax={bm['lambda_max']:6d}  "
                  f"C_max={100*bm['C_max']:7.3f}%  "
                  f"[{elapsed:.3f}s]")

            rows_t2.append([b, label, ep,
                             bm['lambda_max'], bm['lambda_dom'],
                             round(100 * bm['C_max'], 4),
                             bm['N_eff'], bm['n_cycles']])
            rows_t3.append([b, label, ep,
                             bm['lambda_bar'],
                             round(100 * bm['pi_long'], 4),
                             tm['cyclic_states'],
                             tm['mean_transient'],
                             tm['max_transient']])
            rows_ep.append([b, label, ep,
                             bm['lambda_max'],
                             round(100 * bm['C_max'], 4),
                             round(100 * bm['pi_long'], 4),
                             zero_basin])

            # Cycle-level records for both endpoint rules.
            bp = binary_output_periods(F, lbl, dep, cl)
            for c in range(len(cl)):
                rows_cycles.append([b,label,ep,c,int(bs[c]),int(cl[c]),int(bp['msb_period'][c]),int(bp['lsb_period'][c])])
            # Seed-weighted diagnostics for saturation (Table 9).
            if ep == 'sat':
                wbm = weighted_binary_metrics(cl, bs, bp, M)
                rows_t8.append([b, label,
                                 wbm['msb_const_seeds'],
                                 wbm['lsb_const_seeds'],
                                 wbm['msb_shorter_pct'],
                                 wbm['lsb_shorter_pct'],
                                 wbm['mean_msb_period'],
                                 wbm['mean_lsb_period']])


# ---------------------------------------------------------------------------
# Write CSVs
# ---------------------------------------------------------------------------

def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  Saved → {path}")

print()
write_csv("results/baseline_table2.csv",   header_t2,  rows_t2)
write_csv("results/baseline_table3.csv",   header_t3,  rows_t3)
write_csv("results/baseline_table8.csv",   header_t8,  rows_t8)
write_csv("results/baseline_endpoint.csv", header_ep,  rows_ep)
write_csv("results/baseline_cycles.csv", ["bits","map","endpoint","cycle_id","basin_size","state_period","msb_period","lsb_period"], rows_cycles)
print("Done.")

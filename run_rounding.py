"""
run_rounding.py
---------------
Quantization-rule sensitivity at b = 16 under saturation: Table 10.

Compares floor division (default) with nearest-integer rounding
(half-up: ties rounded upward) for three baseline configurations.

The symmetric tent map is already integer-valued; both quantizers coincide.

Output
------
results/rounding_table9.csv
"""

import os, csv, time
import numpy as np

from maps    import (build_logistic, build_symmetric_tent, build_skew_tent)
from graph_fast import decompose, warmup

warmup()  # JIT warm-up
from metrics import basin_metrics, transient_metrics

os.makedirs("results", exist_ok=True)

B = 16
M = 1 << B

CONFIGS = [
    ("Logistic",        "logistic"),
    ("Symmetric tent",  "symtent"),
    ("Skew-tent p=3/8", "skewtent_3_8"),
]

QUANTIZERS = ["floor", "halfup"]


def build_map(name, quantizer):
    P38 = (3 * M) // 8
    if name == "logistic":
        return build_logistic(B, 'sat', quantizer)
    elif name == "symtent":
        # Quantizer has no effect; use floor
        return build_symmetric_tent(B, 'sat')
    elif name == "skewtent_3_8":
        return build_skew_tent(B, P38, 'sat', quantizer)
    else:
        raise ValueError(name)


print("=" * 60)
print(f"Quantization-rule sensitivity  (b={B}, saturation)")
print("=" * 60)

rows = []
header = [
    "map",
    "floor_lambda_max", "halfup_lambda_max",
    "floor_C_max_pct",  "halfup_C_max_pct",
    "halfup_mean_transient",
]

for label, name in CONFIGS:
    row = [label]
    details = {}
    for q in QUANTIZERS:
        F = build_map(name, q)
        _, dep, cl, bs = decompose(F)
        bm = basin_metrics(cl, bs, M)
        tm = transient_metrics(dep)
        details[q] = (bm['lambda_max'],
                      round(100 * bm['C_max'], 3),
                      tm['mean_transient'])

        print(f"  {label:22s}  {q:6s}  "
              f"λmax={bm['lambda_max']:6d}  "
              f"C_max={100*bm['C_max']:7.3f}%  "
              f"mean_transient={tm['mean_transient']:.2f}")

    row += [
        details['floor'][0],  details['halfup'][0],
        details['floor'][1],  details['halfup'][1],
        details['halfup'][2],
    ]
    rows.append(row)

print()
path = "results/rounding_table9.csv"
with open(path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(rows)
print(f"  Saved → {path}")
print("Done.")

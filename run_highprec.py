"""
run_highprec.py
---------------
Higher-precision saturation results for selected configurations: Table 12.

Extends five baseline configurations to b = 20 and b = 22
(1,048,576 and 4,194,304 states respectively).

Selected configurations:
  - Logistic
  - Symmetric tent
  - Skew-tent  p = 3/8    (j=12 on 32-pt grid)
  - Skew-tent  p = 23/32  (best on 31-pt grid at 16 bits)
  - Skew-tent  p = 17/64  (best on 63-pt grid at 16 bits)

All use saturation endpoint and floor quantization.

Output
------
results/highprec_table11.csv
"""

import os, csv, time
import numpy as np

from maps    import build_logistic, build_symmetric_tent, build_skew_tent
from graph_fast import decompose, warmup

warmup()  # JIT warm-up
from metrics import basin_metrics, transient_metrics

os.makedirs("results", exist_ok=True)

BIT_WIDTHS = [16, 20, 22]


def build(name, b):
    M = 1 << b
    if name == "logistic":
        return build_logistic(b, 'sat')
    elif name == "symtent":
        return build_symmetric_tent(b, 'sat')
    elif name == "skewtent_3_8":
        return build_skew_tent(b, (3  * M) // 8,  'sat')
    elif name == "skewtent_23_32":
        return build_skew_tent(b, (23 * M) // 32, 'sat')
    elif name == "skewtent_17_64":
        return build_skew_tent(b, (17 * M) // 64, 'sat')
    raise ValueError(name)


CONFIGS = [
    ("Logistic",           "logistic"),
    ("Symmetric tent",     "symtent"),
    ("Skew-tent p=3/8",    "skewtent_3_8"),
    ("Skew-tent p=23/32",  "skewtent_23_32"),
    ("Skew-tent p=17/64",  "skewtent_17_64"),
]

print("=" * 65)
print("Higher-precision saturation results  (Table 12)")
print("=" * 65)

rows   = []
header = [
    "bits", "map",
    "lambda_max", "lambda_dom",
    "C_max_pct", "lambda_bar", "pi_long_pct",
    "elapsed_s",
]

for b in BIT_WIDTHS:
    M = 1 << b
    print(f"\n  b = {b}  (M = {M:,})")
    for label, name in CONFIGS:
        t0 = time.perf_counter()
        F  = build(name, b)
        _, dep, cl, bs = decompose(F)
        elapsed = time.perf_counter() - t0

        bm = basin_metrics(cl, bs, M)
        tm = transient_metrics(dep)

        print(f"    {label:25s}  λmax={bm['lambda_max']:8d}  "
              f"λdom={bm['lambda_dom']:8d}  "
              f"C_max={100*bm['C_max']:7.4f}%  "
              f"[{elapsed:.3f}s]")

        rows.append([
            b, label,
            bm['lambda_max'], bm['lambda_dom'],
            round(100 * bm['C_max'], 6),
            bm['lambda_bar'],
            round(100 * bm['pi_long'], 6),
            round(elapsed, 3),
        ])

print()
path = "results/highprec_table11.csv"
with open(path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(rows)
print(f"  Saved → {path}")
print("Done.")

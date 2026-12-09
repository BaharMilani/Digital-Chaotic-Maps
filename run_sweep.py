"""
run_sweep.py
------------
Skew-tent parameter sweep over the 31-point dyadic grid: Tables 5, 6, 7.

Grid: p = j/32, j = 1, ..., 31  (all three precisions b = 8, 12, 16)
Endpoint convention: saturation throughout.

Also evaluates all 15 complementary peak pairs (j, 32-j) at 16 bits.

Outputs
-------
results/sweep_full_grid.csv          — full 93-configuration grid (Table 6 source)
results/sweep_top8_16bit.csv         — top-8 peaks at 16 bits (Table 5)
results/sweep_period_extrema.csv     — min/max periods per precision (Table 6)
results/sweep_complementary.csv      — complementary pairs at 16 bits (Table 7)
"""

import os, csv, time
import numpy as np

from maps    import build_skew_tent, dyadic_peak_positions
from graph_fast import decompose, warmup

warmup()  # JIT warm-up
from metrics import basin_metrics, transient_metrics

os.makedirs("results", exist_ok=True)

BIT_WIDTHS   = [8, 12, 16]
DENOMINATOR  = 32
N_PEAKS      = DENOMINATOR - 1   # 31

print("=" * 60)
print("Skew-tent parameter sweep  (Tables 5, 6, 7)")
print("=" * 60)


# ---------------------------------------------------------------------------
# Full grid sweep
# ---------------------------------------------------------------------------

all_rows = []     # one row per (b, j)
header_full = ["bits", "j", "peak_p", "P",
                "lambda_max", "lambda_dom",
                "C_max_pct", "N_eff",
                "lambda_bar", "pi_long_pct",
                "cyclic_states", "mean_transient", "max_transient"]

for b in BIT_WIDTHS:
    M = 1 << b
    peaks, js = dyadic_peak_positions(b, DENOMINATOR)

    t_start = time.perf_counter()
    for j, P in zip(js, peaks):
        F = build_skew_tent(b, P, endpoint='sat')
        lbl, dep, cl, bs = decompose(F)

        bm = basin_metrics(cl, bs, M)
        tm = transient_metrics(dep)

        p_str = f"{j}/{DENOMINATOR}"
        all_rows.append([
            b, j, p_str, P,
            bm['lambda_max'], bm['lambda_dom'],
            round(100 * bm['C_max'], 3), bm['N_eff'],
            bm['lambda_bar'], round(100 * bm['pi_long'], 3),
            tm['cyclic_states'],
            tm['mean_transient'], tm['max_transient'],
        ])

    elapsed = time.perf_counter() - t_start
    print(f"  b={b:2d}: {N_PEAKS} peaks  [{elapsed:.2f}s]")


# ---------------------------------------------------------------------------
# Table 6: period extrema per precision
# ---------------------------------------------------------------------------

rows_extrema = []
header_ext = ["bits", "smallest_max_period", "largest_max_period",
              "maximizing_j", "maximizing_p", "largest_basin_at_max_pct"]

for b in BIT_WIDTHS:
    b_rows = [r for r in all_rows if r[0] == b]
    lmax_values = [r[4] for r in b_rows]  # lambda_max column

    min_lmax = min(lmax_values)
    max_lmax = max(lmax_values)
    best_row = max(b_rows, key=lambda r: r[4])

    rows_extrema.append([
        b, min_lmax, max_lmax,
        best_row[1],             # j
        best_row[2],             # p string
        best_row[6],             # C_max_pct at maximizing peak
    ])


# ---------------------------------------------------------------------------
# Table 5: top-8 peaks at 16 bits by lambda_max
# ---------------------------------------------------------------------------

rows_16 = [r for r in all_rows if r[0] == 16]
top8    = sorted(rows_16, key=lambda r: r[4], reverse=True)[:8]

header_top8 = ["peak_p", "lambda_max", "lambda_dom", "C_max_pct", "N_eff"]
rows_top8   = [[r[2], r[4], r[5], r[6], r[7]] for r in top8]


# ---------------------------------------------------------------------------
# Table 7: complementary peak pairs at 16 bits
# ---------------------------------------------------------------------------

b16    = 16
M16    = 1 << b16
pairs  = [(j, DENOMINATOR - j) for j in range(1, 16)]  # all 15 pairs

rows_comp  = []
header_comp = ["j", "peak_p", "comp_p", "lambda_max_p", "lambda_max_comp"]

peaks_all, js_all = dyadic_peak_positions(b16, DENOMINATOR)
# Build a lookup: j -> lambda_max (already computed above)
lmax_lookup = {r[1]: r[4] for r in rows_16}

print()
print("  Complementary pairs at b=16:")
for j, j_comp in pairs:
    p_str      = f"{j}/{DENOMINATOR}"
    p_comp_str = f"{j_comp}/{DENOMINATOR}"
    lmax_p     = lmax_lookup[j]
    lmax_comp  = lmax_lookup[j_comp]
    rows_comp.append([j, p_str, p_comp_str, lmax_p, lmax_comp])
    print(f"    p={p_str:5s}  λmax={lmax_p:5d}   "
          f"1-p={p_comp_str:5s}  λmax={lmax_comp:5d}")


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
write_csv("results/sweep_full_grid.csv",    header_full, all_rows)
write_csv("results/sweep_period_extrema.csv", header_ext, rows_extrema)
write_csv("results/sweep_top8_16bit.csv",   header_top8, rows_top8)
write_csv("results/sweep_complementary.csv", header_comp, rows_comp)
print("Done.")

"""
run_grids.py
------------
Nested dyadic grid experiments at b = 16 and grid-level product
references: Tables 10 and 12 (Section 5.7–5.8).

Grids:
  63-point  : p = j/64,  j = 1, ..., 63
  127-point : p = j/128, j = 1, ..., 127

Grid-level reference seeds:
  63-point  → PCG64 seed 20261126  (500 replicates)
  127-point → 63-point stream (even j) + PCG64 seed 20261127 (odd j)

Outputs
-------
results/grid_63pt.csv, results/grid_127pt.csv
results/grid_top5_63pt.csv       Table 11
results/grid_nested_maxima.csv
results/grid_table12.csv         Table 13
results/grid_ref_63pt.csv, results/grid_ref_127pt.csv
results/grid_ref_summary.csv
"""

import os, csv, sys, time
import numpy as np

from maps       import build_skew_tent, dyadic_peak_positions
from graph_fast import decompose, warmup
from metrics    import basin_metrics, transient_metrics
from references import permute_sources, upper_tail_rank, mc_std_error

os.makedirs("results", exist_ok=True)

B            = 16
M            = 1 << B
N_REPLICATES = 500
SEED_63      = 20261126
SEED_127_ODD = 20261127

# --- JIT warm-up ---
warmup()


# ---------------------------------------------------------------------------
# Helper: enumerate a full grid
# ---------------------------------------------------------------------------

def run_grid(b, denominator):
    peaks, js = dyadic_peak_positions(b, denominator)
    M_local   = 1 << b
    rows   = []
    F_list = []
    for j, P in zip(js, peaks):
        F = build_skew_tent(b, P, 'sat')
        F_list.append(F)
        _, dep, cl, bs = decompose(F)
        bm = basin_metrics(cl, bs, M_local)
        tm = transient_metrics(dep)
        rows.append({'j': j, 'denominator': denominator,
                     'p': f"{j}/{denominator}", 'P': P, **bm, **tm})
    return rows, F_list


def progress(current, total, label="", width=40):
    pct  = current / total
    done = int(width * pct)
    bar  = "█" * done + "░" * (width - done)
    sys.stdout.write(f"\r  [{bar}] {current:4d}/{total}  {label}")
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# 63-point grid
# ---------------------------------------------------------------------------

print("=" * 60)
print("63-point grid  (b=16, saturation)")
print("=" * 60)
t0 = time.perf_counter()
rows_63, F_list_63 = run_grid(B, 64)
print(f"  63 peaks enumerated  [{time.perf_counter()-t0:.1f}s]")
obs_max_63 = max(r['lambda_max'] for r in rows_63)
best_63    = max(rows_63, key=lambda r: r['lambda_max'])
print(f"  Grid maximum: λmax = {obs_max_63}  at p = {best_63['p']}")


# ---------------------------------------------------------------------------
# 127-point grid
# ---------------------------------------------------------------------------

print()
print("=" * 60)
print("127-point grid  (b=16, saturation)")
print("=" * 60)
t0 = time.perf_counter()
rows_127, F_list_127 = run_grid(B, 128)
print(f"  127 peaks enumerated  [{time.perf_counter()-t0:.1f}s]")
obs_max_127 = max(r['lambda_max'] for r in rows_127)
best_127    = max(rows_127, key=lambda r: r['lambda_max'])
print(f"  Grid maximum: λmax = {obs_max_127}  at p = {best_127['p']}")


# ---------------------------------------------------------------------------
# 63-point grid-level reference
# ---------------------------------------------------------------------------

print()
print(f"63-point grid-level reference  (n={N_REPLICATES}, seed={SEED_63})")
t0     = time.perf_counter()
rng_63 = np.random.default_rng(np.random.PCG64(SEED_63))
T_63   = np.zeros(N_REPLICATES, dtype=np.int64)

reuse_archive = '--skip-refs' in sys.argv or '--reuse-archived-grid' in sys.argv
if reuse_archive:
    print("  Reusing explicitly requested archived 63-point matrix (no new random graphs).")
    null63 = np.loadtxt('archived_reference/grid_ref_matrix_63.csv',delimiter=',',skiprows=1,dtype=np.int64)
    assert null63.shape == (N_REPLICATES,63)
else:
    null63 = np.empty((N_REPLICATES, 63), dtype=np.int64)
    for j, F in enumerate(F_list_63):
        for r in range(N_REPLICATES):
            F_rand = rng_63.permutation(F.astype(np.int32, copy=False))
            _, _, cl, _ = decompose(F_rand)
            null63[r, j] = int(np.max(cl))
        progress(j + 1, 63)
T_63 = null63.max(axis=1)

print()  # newline after progress bar

ref_mean_63  = float(np.mean(T_63))
ref_p025_63  = float(np.percentile(T_63, 2.5))
ref_p975_63  = float(np.percentile(T_63, 97.5))
count_63     = int(np.sum(T_63 >= obs_max_63))
r_upper_63   = upper_tail_rank(obs_max_63, T_63)
se_63        = mc_std_error(count_63, N_REPLICATES)

print(f"  Observed max={obs_max_63}  ref_mean={ref_mean_63:.2f}  "
      f"[{ref_p025_63:.2f}–{ref_p975_63:.2f}]  "
      f"upper-tail rank={r_upper_63:.4f}  "
      f"[{time.perf_counter()-t0:.1f}s]")


# ---------------------------------------------------------------------------
# 127-point grid-level reference
# ---------------------------------------------------------------------------

print()
print(f"127-point grid-level reference  (n={N_REPLICATES}, seeds={SEED_63}/{SEED_127_ODD})")
t0 = time.perf_counter()

even_indices = [i for i, r in enumerate(rows_127) if r['j'] % 2 == 0]
odd_indices  = [i for i, r in enumerate(rows_127) if r['j'] % 2 == 1]
F_even = [F_list_127[i] for i in even_indices]
F_odd  = [F_list_127[i] for i in odd_indices]

rng_127_odd = np.random.default_rng(np.random.PCG64(SEED_127_ODD))
null127 = np.empty((N_REPLICATES, 127), dtype=np.int64)
null127[:, even_indices] = null63
if reuse_archive:
    print("  Reusing explicitly requested archived 127-point matrix (no new random graphs).")
    null127 = np.loadtxt('archived_reference/grid_ref_matrix_127.csv',delimiter=',',skiprows=1,dtype=np.int64)
    assert null127.shape == (N_REPLICATES,127)
    assert np.array_equal(null127[:,even_indices],null63)
else:
    for j, F in zip(odd_indices, F_odd):
        for r in range(N_REPLICATES):
            F_rand = rng_127_odd.permutation(F.astype(np.int32, copy=False))
            _, _, cl, _ = decompose(F_rand)
            null127[r, j] = int(np.max(cl))
        progress(j // 2 + 1, 64)
T_127 = null127.max(axis=1)
np.savetxt('results/grid_ref_matrix_63.csv', null63, fmt='%d', delimiter=',', header=','.join(f'p_{j}_64' for j in range(1,64)), comments='')
np.savetxt('results/grid_ref_matrix_127.csv', null127, fmt='%d', delimiter=',', header=','.join(f'p_{j}_128' for j in range(1,128)), comments='')

print()
print('  Reference data provenance:', 'archived matrices reused' if reuse_archive else 'new PCG64 permutations')

ref_mean_127 = float(np.mean(T_127))
ref_p025_127 = float(np.percentile(T_127, 2.5))
ref_p975_127 = float(np.percentile(T_127, 97.5))
count_127    = int(np.sum(T_127 >= obs_max_127))
r_upper_127  = upper_tail_rank(obs_max_127, T_127)
se_127       = mc_std_error(count_127, N_REPLICATES)

print(f"  Observed max={obs_max_127}  ref_mean={ref_mean_127:.2f}  "
      f"[{ref_p025_127:.2f}–{ref_p975_127:.2f}]  "
      f"upper-tail rank={r_upper_127:.4f}  "
      f"[{time.perf_counter()-t0:.1f}s]")


# ---------------------------------------------------------------------------
# Tables and CSVs
# ---------------------------------------------------------------------------

top5_63 = sorted(rows_63, key=lambda r: r['lambda_max'], reverse=True)[:5]
header_top5 = ["peak_p", "lambda_max", "lambda_dom", "C_max_pct", "N_eff"]
rows_top5   = [[r['p'], r['lambda_max'], r['lambda_dom'],
                round(100*r['C_max'], 3), r['N_eff']] for r in top5_63]

objectives = {
    "lambda_max":  ("Maximum period",        lambda r: r['lambda_max']),
    "lambda_bar":  ("Mean period",            lambda r: r['lambda_bar']),
    "pi_long":     ("Longest-cycle prob (%)", lambda r: r['pi_long']),
    "lambda_dom":  ("Dominant period",        lambda r: r['lambda_dom']),
    "N_eff":       ("Effective basins",       lambda r: r['N_eff']),
}
rows_t12   = []
header_t12 = ["objective", "peak_p", "value"]
for key, (obj_label, fn) in objectives.items():
    for r in sorted(rows_127, key=fn, reverse=True)[:3]:
        val = fn(r)
        if key == "pi_long":
            val = round(100 * val, 6)
        rows_t12.append([obj_label, r['p'], val])

grid_header = ["j", "denominator", "p", "P",
               "lambda_max", "lambda_dom", "C_max_pct", "N_eff",
               "lambda_bar", "pi_long_pct",
               "cyclic_states", "mean_transient", "max_transient"]

def grid_to_rows(rows_list):
    return [[r['j'], r['denominator'], r['p'], r['P'],
             r['lambda_max'], r['lambda_dom'],
             round(100*r['C_max'], 4), r['N_eff'],
             r['lambda_bar'], round(100*r['pi_long'], 6),
             r['cyclic_states'], r['mean_transient'], r['max_transient']]
            for r in rows_list]

def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  Saved → {path}")

print()
write_csv("results/grid_63pt.csv",         grid_header,  grid_to_rows(rows_63))
write_csv("results/grid_127pt.csv",        grid_header,  grid_to_rows(rows_127))
write_csv("results/grid_top5_63pt.csv",    header_top5,  rows_top5)
write_csv("results/grid_table12.csv",      header_t12,   rows_t12)
write_csv("results/grid_nested_maxima.csv",
          ["n_points", "grid", "lambda_max", "maximizing_p"],
          [[31, "1/32..31/32", max(r['lambda_max'] for r in rows_63 if r['j'] % 2 == 0),
            f"{max((r for r in rows_63 if r['j'] % 2 == 0),key=lambda r:r['lambda_max'])['j']//2}/32"],
           [63, "1/64..63/64", obs_max_63, best_63['p']],
           [127, "1/128..127/128", obs_max_127, best_127['p']]])
write_csv("results/grid_ref_63pt.csv",
          ["replicate", "T"],
          [[i+1, int(v)] for i, v in enumerate(T_63)])
write_csv("results/grid_ref_127pt.csv",
          ["replicate", "T"],
          [[i+1, int(v)] for i, v in enumerate(T_127)])
write_csv("results/grid_ref_summary.csv",
          ["grid","obs_max","ref_mean","ref_p025","ref_p975",
           "upper_tail_rank","mc_se","exceedance_count"],
          [[63,  obs_max_63,  round(ref_mean_63,2),
            round(ref_p025_63,2), round(ref_p975_63,2),
            round(r_upper_63,4), round(se_63,4), count_63],
           [127, obs_max_127, round(ref_mean_127,2),
            round(ref_p025_127,2), round(ref_p975_127,2),
            round(r_upper_127,4), round(se_127,4), count_127]])
print("Done.")

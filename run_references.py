"""
run_references.py
-----------------
Configuration-level degree-matched randomized references: Table 8.

Five 16-bit configurations, 500 replicates each.  Single-pass: collects
max period, basin concentration, and cyclic-state count in one sweep.

Seeds (PCG64):
    logistic                 → 20261201
    symmetric tent           → 20261202
    skew-tent  p = 3/8       → 20261203
    skew-tent  p = 23/32     → 20261204
    skew-tent  p = 17/64     → 20261205

Outputs
-------
results/ref_replicates.csv   — raw replicates (2500 rows)
results/ref_table7.csv       — Table 8 summary
"""

import os, csv, sys, time
import numpy as np

from maps       import build_logistic, build_symmetric_tent, build_skew_tent
from graph_fast import decompose, warmup
from metrics    import basin_metrics, transient_metrics
from references import permute_sources, lower_tail_rank, mc_std_error

os.makedirs("results", exist_ok=True)

warmup()   # JIT warm-up

B            = 16
M            = 1 << B
N_REPLICATES = 500

CONFIGS = [
    ("Logistic",           build_logistic(B, 'sat'),               20261201),
    ("Symmetric tent",     build_symmetric_tent(B, 'sat'),          20261202),
    ("Skew-tent p=3/8",    build_skew_tent(B, (3*M)//8,  'sat'),   20261203),
    ("Skew-tent p=23/32",  build_skew_tent(B, (23*M)//32,'sat'),   20261204),
    ("Skew-tent p=17/64",  build_skew_tent(B, (17*M)//64,'sat'),   20261205),
]

print("=" * 65)
print(f"Configuration-level degree-matched references  (b={B}, n={N_REPLICATES})")
print("=" * 65)

rows_summary    = []
rows_replicates = []

header_summary = ["map","obs_lambda_max","ref_mean","ref_p025","ref_p975",
                  "lower_tail_rank","mc_se",
                  "obs_C_max","ref_mean_C_max",
                  "obs_cyclic","ref_mean_cyclic"]
header_rep = ["map","replicate","max_period"]

for label, F, seed in CONFIGS:
    t0 = time.perf_counter()

    # Deterministic metrics
    lbl, dep, cl, bs = decompose(F)
    bm = basin_metrics(cl, bs, M)
    tm = transient_metrics(dep)
    obs = bm['lambda_max']

    # Single-pass reference ensemble
    rng = np.random.default_rng(np.random.PCG64(seed))
    ref_max    = np.empty(N_REPLICATES, dtype=np.int64)
    ref_C_max  = np.empty(N_REPLICATES, dtype=np.float64)
    ref_cyclic = np.empty(N_REPLICATES, dtype=np.int64)

    for s in range(N_REPLICATES):
        F_r = permute_sources(F, rng)
        _, _, cl_r, bs_r = decompose(F_r)
        bm_r = basin_metrics(cl_r, bs_r, M)
        ref_max[s]    = bm_r['lambda_max']
        ref_C_max[s]  = bm_r['C_max']
        ref_cyclic[s] = int(np.sum(cl_r))   # total cyclic states

        if (s + 1) % 100 == 0:
            sys.stdout.write(f"\r  {label:25s}  [{s+1:3d}/{N_REPLICATES}]  "
                             f"elapsed {time.perf_counter()-t0:.0f}s")
            sys.stdout.flush()

    elapsed = time.perf_counter() - t0
    print(f"\r  {label:25s}  obs={obs:6d}  "
          f"ref_mean={np.mean(ref_max):8.2f}  "
          f"r_lower={lower_tail_rank(obs, ref_max):.4f}  "
          f"[{elapsed:.1f}s]       ")

    count   = int(np.sum(ref_max <= obs))
    rows_summary.append([
        label, obs,
        round(float(np.mean(ref_max)), 2),
        round(float(np.percentile(ref_max, 2.5)), 2),
        round(float(np.percentile(ref_max, 97.5)), 2),
        round(lower_tail_rank(obs, ref_max), 4),
        round(mc_std_error(count, N_REPLICATES), 4),
        round(bm['C_max'], 6),
        round(float(np.mean(ref_C_max)), 6),
        tm['cyclic_states'],
        round(float(np.mean(ref_cyclic)), 1),
    ])
    for s, mp in enumerate(ref_max):
        rows_replicates.append([label, s + 1, int(mp)])

def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  Saved → {path}")

print()
write_csv("results/ref_table7.csv",     header_summary, rows_summary)
write_csv("results/ref_replicates.csv", header_rep,     rows_replicates)
print("Done.")

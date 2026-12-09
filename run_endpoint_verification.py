"""Independent reverse-reachability verification of Proposition 3 and Corollary 1 (Table 4)."""
import csv
from pathlib import Path
import numpy as np
from maps import build_logistic, build_symmetric_tent, build_skew_tent
from graph import decompose

M = 1 << 16
configs = [("Logistic", lambda e: build_logistic(16, e), M//2),
           ("Symmetric tent", lambda e: build_symmetric_tent(16, e), M//2)]
for j,d in [(3,8),(23,32),(17,64)]:
    configs.append((f"Skew-tent {j}/{d}", lambda e,j=j,d=d: build_skew_tent(16,j*M//d,e), j*M//d))
rows=[]
for name, build, h in configs:
    F, G = build('sat'), build('wrap')
    assert F[0] == G[0] == 0 and np.all(F[1:] != 0)
    assert np.array_equal(np.flatnonzero(F != G), [h]) and G[h] == 0
    predecessors = [[] for _ in F]
    for u,v in enumerate(F):
        predecessors[int(v)].append(u)
    seen, stack = {h}, [h]
    while stack:
        for u in predecessors[stack.pop()]:
            if u not in seen:
                seen.add(u); stack.append(u)
    labels, _, lengths, basins = decompose(F)
    g_labels, _, g_lengths, g_basins = decompose(G)
    reach = len(seen)
    predicted_zero = reach + 1
    actual_zero = int(g_basins[g_labels[0]])
    peak_period = int(lengths[labels[h]])
    predicted = reach * (1 - peak_period)
    actual = int(np.dot(g_lengths,g_basins)) - int(np.dot(lengths,basins))
    assert predicted_zero == actual_zero and predicted == actual
    rows.append([name,reach,predicted_zero,actual_zero,peak_period,predicted,actual])
path=Path('results/endpoint_corollary_verification.csv')
path.parent.mkdir(exist_ok=True)
with path.open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['map','peak_reachability','predicted_zero_basin','observed_zero_basin','peak_eventual_period','predicted_delta_times_M','observed_delta_times_M'])
    writer.writerows(rows)
print(f"All five endpoint and mean-period identities verified. Saved {path}.")

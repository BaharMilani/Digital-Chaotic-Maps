"""
graph.py
--------
Exact functional-graph decomposition following Algorithm 1 of the paper.

Every deterministic transition function F : S_b -> S_b induces a functional
graph with out-degree one at every vertex.  The decomposition:

  1. Identifies all periodic attractors (cycles) using Kahn's topological
     peeling (Kahn, 1962).
  2. Labels every transient state with the cycle it eventually reaches.
  3. Records transient depths.

Time and space: O(M) per configuration.

References
----------
Kahn, A. B. (1962). Topological sorting of large networks.
    Communications of the ACM, 5(11), 558-562.
"""

import numpy as np
from collections import deque


def decompose(F: np.ndarray):
    """
    Exact functional-graph decomposition (Algorithm 1).

    Parameters
    ----------
    F : np.ndarray, dtype int64, shape (M,)
        Transition function.  F[k] is the successor of state k.

    Returns
    -------
    label : np.ndarray, dtype int64, shape (M,)
        Cycle identifier (0-indexed) for every state.
    depth : np.ndarray, dtype int64, shape (M,)
        Transient depth.  depth[k] = 0 iff k is a cyclic state.
    cycle_lengths : list of int
        Length λ_c of each cycle c.
    basin_sizes : np.ndarray, dtype int64, shape (n_cycles,)
        Total basin size B_c (cyclic + transient states) for each cycle c.
    """
    M = len(F)
    UNASSIGNED = np.int64(-1)

    # ------------------------------------------------------------------
    # Step 2 — in-degree computation
    # ------------------------------------------------------------------
    indeg = np.zeros(M, dtype=np.int64)
    for k in range(M):
        indeg[F[k]] += 1

    # ------------------------------------------------------------------
    # Steps 3–9 — Kahn's peeling: remove zero-in-degree nodes iteratively
    # ------------------------------------------------------------------
    label = np.full(M, UNASSIGNED, dtype=np.int64)
    depth = np.zeros(M, dtype=np.int64)

    queue = deque(int(v) for v in range(M) if indeg[v] == 0)
    removal_order = []

    while queue:
        u = queue.popleft()
        removal_order.append(u)
        v = int(F[u])
        indeg[v] -= 1
        if indeg[v] == 0:
            queue.append(v)

    # ------------------------------------------------------------------
    # Steps 10–13 — Identify cycles: nodes remaining with indeg > 0
    # ------------------------------------------------------------------
    cycle_lengths = []
    cycle_id = np.int64(0)

    for v in range(M):
        if indeg[v] > 0 and label[v] == UNASSIGNED:
            # Walk the cycle from v until we revisit a labeled node
            cur = v
            while label[cur] == UNASSIGNED:
                label[cur] = cycle_id
                cur = int(F[cur])
            cycle_lengths.append(int(cycle_id - label[cur] + cycle_id + 1)
                                  if False else None)  # placeholder

    # Recompute cycle lengths accurately by traversal
    cycle_lengths = []
    cycle_id = np.int64(0)
    label[:] = UNASSIGNED

    for v in range(M):
        if indeg[v] > 0 and label[v] == UNASSIGNED:
            # Traverse and collect cycle nodes
            cycle_nodes = []
            cur = v
            while label[cur] == UNASSIGNED:
                label[cur] = cycle_id
                cycle_nodes.append(cur)
                cur = int(F[cur])
            cycle_lengths.append(len(cycle_nodes))
            cycle_id += 1

    # ------------------------------------------------------------------
    # Steps 14–16 — Propagate labels and depths in reverse removal order
    # ------------------------------------------------------------------
    for u in reversed(removal_order):
        v = int(F[u])
        label[u] = label[v]
        depth[u] = depth[v] + 1

    # ------------------------------------------------------------------
    # Step 17 — Basin sizes
    # ------------------------------------------------------------------
    n_cycles = len(cycle_lengths)
    basin_sizes = np.zeros(n_cycles, dtype=np.int64)
    for k in range(M):
        basin_sizes[int(label[k])] += 1

    return label, depth, np.array(cycle_lengths, dtype=np.int64), basin_sizes


def cyclic_states_by_cycle(label: np.ndarray, depth: np.ndarray,
                            n_cycles: int):
    """
    Return a list of arrays; entry c holds the cyclic states of cycle c,
    in arbitrary order.
    """
    M = len(label)
    result = [[] for _ in range(n_cycles)]
    for k in range(M):
        if depth[k] == 0:
            result[int(label[k])].append(k)
    return [np.array(lst, dtype=np.int64) for lst in result]


def ordered_cycle_traversal(F: np.ndarray, start: int, length: int):
    """
    Return the cyclic states of one cycle in traversal order,
    starting from `start`.
    """
    states = np.empty(length, dtype=np.int64)
    cur = start
    for i in range(length):
        states[i] = cur
        cur = int(F[cur])
    return states

"""
references.py
-------------
Degree-matched randomized functional graphs (Section 4.2 of the paper).

Construction
------------
Given a transition vector F of length M, draw a uniform permutation σ of
the M source indices and define:

    F_σ(i) = F(σ(i))          [Eq. 6]

Since this permutes the rows of F, every destination vertex d retains
exactly its original labeled in-degree (the number of sources mapping to d),
while correlations between source position and destination are removed.

The ensemble does NOT preserve:
- Spatial proximity between source and destination
- Adjacency ordering or temporal autocorrelation of orbits
- The piecewise-linear geometry of the original map
- The fixed-point property of state 0

It therefore serves as a restricted structural reference, not a model
of the original chaotic dynamics.

Random seeds (PCG64, as in the paper)
--------------------------------------
Configuration-level (Table 8, 500 replicates each):
    logistic              → 20261201
    symmetric tent        → 20261202
    skew-tent p = 3/8     → 20261203
    skew-tent p = 23/32   → 20261204
    skew-tent p = 17/64   → 20261205

Grid-level (Sections 4.5 and 5.8):
    63-point  grid        → 20261126
    127-point grid (odd)  → 20261127  (even columns reuse 20261126)
"""

import numpy as np
from graph_fast import decompose, warmup


# ---------------------------------------------------------------------------
# Single-configuration reference
# ---------------------------------------------------------------------------

def permute_sources(F: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    One degree-matched random graph via source permutation.

    F_σ[i] = F[σ(i)], where σ ~ Uniform(S_M).
    """
    sigma = rng.permutation(len(F))
    return F[sigma]


def configuration_reference(F: np.ndarray,
                             n_replicates: int,
                             seed: int) -> np.ndarray:
    """
    Generate n_replicates degree-matched random graphs from F and
    record the maximum cycle length in each replicate.

    Parameters
    ----------
    F            : int64 transition array of length M
    n_replicates : 500 in the paper
    seed         : PCG64 seed for reproducibility

    Returns
    -------
    max_periods : int64 array of shape (n_replicates,)
    """
    rng = np.random.default_rng(np.random.PCG64(seed))
    max_periods = np.empty(n_replicates, dtype=np.int64)

    for s in range(n_replicates):
        F_rand = permute_sources(F, rng)
        _, _, cycle_lengths, _ = decompose(F_rand)
        max_periods[s] = int(np.max(cycle_lengths)) if len(cycle_lengths) else 0

    return max_periods


# ---------------------------------------------------------------------------
# Rank statistics  (Eqs. 7 and Section 4.5)
# ---------------------------------------------------------------------------

def lower_tail_rank(obs: int, reference: np.ndarray) -> float:
    """
    Lower-tail Monte Carlo rank with finite-ensemble adjustment (Eq. 7).

        r_lower = (1 + #{s : λ_max^(s) ≤ λ_max^obs}) / (n + 1)

    With n = 500 replicates the denominator is 501.
    """
    n = len(reference)
    count = int(np.sum(reference <= obs))
    return (1 + count) / (n + 1)


def upper_tail_rank(obs: int, reference: np.ndarray) -> float:
    """
    Upper-tail Monte Carlo rank with finite-ensemble adjustment.

        r_upper = (1 + #{s : T(r) ≥ T(obs)}) / (n + 1)

    Used for grid-level product references (Section 4.5).
    """
    n = len(reference)
    count = int(np.sum(reference >= obs))
    return (1 + count) / (n + 1)


def mc_std_error(count: int, n: int) -> float:
    """
    Monte Carlo standard error of an exceedance proportion p̂ = count/n.

        SE = sqrt(p̂(1 - p̂) / n)
    """
    p_hat = count / n
    return float(np.sqrt(p_hat * (1.0 - p_hat) / n))


# ---------------------------------------------------------------------------
# Grid-level product reference  (Section 4.5)
# ---------------------------------------------------------------------------

def grid_reference(F_list: list,
                   n_replicates: int,
                   seed: int) -> np.ndarray:
    """
    Grid-level product reference for a list of transition functions.

    For each replicate r, one permutation is drawn independently for
    each peak position j, giving a grid of randomized graphs.
    The reference statistic is T(r) = max_j λ_max^(r,j).

    Parameters
    ----------
    F_list       : list of M int64 arrays, one per peak position
    n_replicates : 500 in the paper
    seed         : PCG64 seed

    Returns
    -------
    T : int64 array of shape (n_replicates,)
        Grid-level maximum cycle length for each replicate.
    """
    rng = np.random.default_rng(np.random.PCG64(seed))
    n_peaks = len(F_list)
    T = np.zeros(n_replicates, dtype=np.int64)

    for F in F_list:
        for r in range(n_replicates):
            F_rand = rng.permutation(F.astype(np.int32, copy=False))
            _, _, cl, _ = decompose(F_rand)
            T[r] = max(T[r], int(np.max(cl)))
    return T

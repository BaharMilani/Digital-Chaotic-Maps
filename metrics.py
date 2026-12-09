"""
metrics.py
----------
Seed-weighted attractor and binary output period metrics.

All basin probabilities assume a uniform seed distribution over S_b.

Structural metrics (Eqs. 4–5 of the paper)
-------------------------------------------
  λ_bar   = Σ_c π_c λ_c          seed-weighted mean eventual period
  C_max   = max_c π_c             largest basin fraction
  λ_dom                           period of the cycle with the largest basin
  π_long  = Σ_{c: λ_c=λ_max} π_c probability of reaching any longest cycle
  H_B     = -Σ_c π_c log2(π_c)   Shannon entropy of basin distribution
  N_eff   = 2^H_B                 effective number of basins

Binary output extractors (Section 3)
--------------------------------------
  MSB(k) = 1{k >= M/2}   threshold-based most-significant bit
  LSB(k) = k mod 2        parity bit
"""

import numpy as np
from typing import List, Tuple
from graph import cyclic_states_by_cycle, ordered_cycle_traversal


# ---------------------------------------------------------------------------
# Basin metrics
# ---------------------------------------------------------------------------

def basin_metrics(cycle_lengths: np.ndarray,
                  basin_sizes: np.ndarray,
                  M: int) -> dict:
    """
    Compute seed-weighted basin metrics (Eqs. 4–5).

    Parameters
    ----------
    cycle_lengths : int64 array, shape (n_cycles,)
    basin_sizes   : int64 array, shape (n_cycles,)
    M             : total number of states (2^b)

    Returns
    -------
    dict with keys:
        n_cycles, lambda_max, lambda_bar, lambda_dom,
        C_max, pi_long, H_B, N_eff
    """
    cycle_lengths = np.asarray(cycle_lengths, dtype=np.float64)
    basin_sizes   = np.asarray(basin_sizes,   dtype=np.float64)
    pi = basin_sizes / M          # basin probabilities

    n_cycles   = len(cycle_lengths)
    lambda_max = int(np.max(cycle_lengths))

    # Seed-weighted mean eventual period
    lambda_bar = float(np.dot(pi, cycle_lengths))

    # Dominant cycle (largest basin)
    dom_idx    = int(np.argmax(basin_sizes))
    lambda_dom = int(cycle_lengths[dom_idx])
    C_max      = float(pi[dom_idx])

    # Probability of reaching any longest cycle
    long_mask  = (cycle_lengths == lambda_max)
    pi_long    = float(np.sum(pi[long_mask]))

    # Shannon entropy and effective basins (Eq. 5)
    pos        = pi > 0
    H_B        = float(-np.sum(pi[pos] * np.log2(pi[pos])))
    N_eff      = float(2.0 ** H_B)

    return {
        'n_cycles':   n_cycles,
        'lambda_max': lambda_max,
        'lambda_bar': lambda_bar,
        'lambda_dom': lambda_dom,
        'C_max':      float(C_max),
        'pi_long':    pi_long,
        'H_B':        H_B,
        'N_eff':      N_eff,
    }


def transient_metrics(depth: np.ndarray) -> dict:
    """Mean and maximum transient depth and cyclic-state count."""
    return {
        'cyclic_states':  int(np.sum(depth == 0)),
        'mean_transient': round(float(np.mean(depth)), 4),
        'max_transient':  int(np.max(depth)),
    }


# ---------------------------------------------------------------------------
# Binary output period analysis
# ---------------------------------------------------------------------------

def _divisors_ascending(n: int) -> List[int]:
    """Return all divisors of n in ascending order."""
    divs = set()
    for i in range(1, int(n ** 0.5) + 1):
        if n % i == 0:
            divs.add(i)
            divs.add(n // i)
    return sorted(divs)


def _fundamental_period(word: np.ndarray, lam: int) -> int:
    """
    Smallest divisor d of lam such that word is d-periodic.

    A word w of length lam is d-periodic iff w[i] == w[i % d] for all i.
    """
    for d in _divisors_ascending(lam):
        if np.all(word == word[np.arange(lam) % d]):
            return d
    return lam   # fallback (should not occur)


def binary_output_periods(F: np.ndarray,
                          label: np.ndarray,
                          depth: np.ndarray,
                          cycle_lengths: np.ndarray) -> dict:
    """
    Compute MSB and LSB output periods for every cycle.

    MSB(k) = 1 if k >= M/2, else 0
    LSB(k) = k mod 2

    For each cycle the cyclic states are traversed in order and the
    fundamental period of the resulting binary word is determined.

    Returns
    -------
    dict with per-cycle arrays:
        msb_period, lsb_period  — fundamental output periods
        msb_const,  lsb_const   — number of seeds with constant output
    """
    M         = len(F)
    M2        = M // 2
    n_cycles  = len(cycle_lengths)
    F_int     = F.astype(np.int64)

    # Per-state binary outputs
    k_arr = np.arange(M, dtype=np.int64)
    msb   = (k_arr >= M2).astype(np.int8)
    lsb   = (k_arr  % 2).astype(np.int8)

    # Cyclic states grouped by cycle (arbitrary order within each group)
    cycle_groups = cyclic_states_by_cycle(label, depth, n_cycles)

    msb_period = np.zeros(n_cycles, dtype=np.int64)
    lsb_period = np.zeros(n_cycles, dtype=np.int64)
    msb_const  = np.zeros(n_cycles, dtype=np.int64)
    lsb_const  = np.zeros(n_cycles, dtype=np.int64)

    for c in range(n_cycles):
        states = cycle_groups[c]
        lam    = int(cycle_lengths[c])
        if len(states) == 0:
            continue

        # Order cyclic states by traversal from states[0]
        ordered = ordered_cycle_traversal(F_int, int(states[0]), lam)

        msb_word = msb[ordered]
        lsb_word = lsb[ordered]

        fp_msb = _fundamental_period(msb_word, lam)
        fp_lsb = _fundamental_period(lsb_word, lam)

        msb_period[c] = fp_msb
        lsb_period[c] = fp_lsb

        # Count seeds with constant output (fundamental period == 1)
        if fp_msb == 1:
            msb_const[c] = int(np.sum(label == c))
        if fp_lsb == 1:
            lsb_const[c] = int(np.sum(label == c))

    return {
        'msb_period': msb_period,
        'lsb_period': lsb_period,
        'msb_const':  msb_const,
        'lsb_const':  lsb_const,
    }


def weighted_binary_metrics(cycle_lengths: np.ndarray,
                             basin_sizes: np.ndarray,
                             bp: dict,
                             M: int) -> dict:
    """
    Seed-weighted binary output period statistics (Table 9 columns).

    Parameters
    ----------
    cycle_lengths : int64 array
    basin_sizes   : int64 array
    bp            : output of binary_output_periods()
    M             : 2^b

    Returns
    -------
    dict with keys:
        msb_const_seeds, lsb_const_seeds,
        msb_shorter_pct, lsb_shorter_pct,
        mean_msb_period, mean_lsb_period
    """
    pi  = basin_sizes.astype(np.float64) / M
    lam = cycle_lengths.astype(np.float64)

    msb_p = bp['msb_period'].astype(np.float64)
    lsb_p = bp['lsb_period'].astype(np.float64)

    return {
        'msb_const_seeds': int(np.sum(basin_sizes[msb_p == 1])),
        'lsb_const_seeds': int(np.sum(basin_sizes[lsb_p == 1])),
        'msb_shorter_pct': round(float(100 * np.sum(pi * (msb_p < lam))), 3),
        'lsb_shorter_pct': round(float(100 * np.sum(pi * (lsb_p < lam))), 3),
        'mean_msb_period': round(float(np.dot(pi, msb_p)), 4),
        'mean_lsb_period': round(float(np.dot(pi, lsb_p)), 4),
    }

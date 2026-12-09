"""
maps.py
-------
Exact integer map transition arrays for logistic, symmetric tent,
and skew-tent chaotic maps under two endpoint conventions.

All arithmetic uses signed 64-bit integers.
For b <= 22, intermediate products stay within int64 range (< 2^46).

Endpoint conventions
--------------------
'sat'  : saturation  — F(k) = min(M-1, R(k))
'wrap' : modular     — F(k) = R(k) mod M

Quantization rules
------------------
Floor  : standard integer (floor) division  — default
Half-up: nearest integer, half-integer ties upward
         Q(a/d) = floor((2a + d) / (2d))
"""

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _apply_endpoint(raw: np.ndarray, M: int, endpoint: str) -> np.ndarray:
    """Apply endpoint convention element-wise to a raw output array."""
    if endpoint == 'sat':
        return np.minimum(M - 1, raw)
    elif endpoint == 'wrap':
        return raw % M
    else:
        raise ValueError(f"Unknown endpoint '{endpoint}'. Use 'sat' or 'wrap'.")


def _halfup(a: np.ndarray, d: int) -> np.ndarray:
    """
    Half-up quantizer: Q_half-up(a/d) = floor((2a + d) / (2d)).

    Parameters
    ----------
    a : int64 array — numerators
    d : int         — denominator (positive)
    """
    return (2 * a + d) // (2 * d)


# ---------------------------------------------------------------------------
# Logistic map  —  R_L(k) = floor(4k(M-k) / M)
# ---------------------------------------------------------------------------

def build_logistic(b: int, endpoint: str = 'sat',
                   quantizer: str = 'floor') -> np.ndarray:
    """
    Integer logistic map on S_b = {0, 1, ..., M-1}, M = 2^b.

    Parameters
    ----------
    b         : bit width (8, 12, 16, 20, or 22)
    endpoint  : 'sat' or 'wrap'
    quantizer : 'floor' or 'halfup'

    Returns
    -------
    F : int64 array of length M, F[k] = next state from k
    """
    M = np.int64(1 << b)
    k = np.arange(M, dtype=np.int64)
    a = 4 * k * (M - k)          # numerator; max ≈ M^2 ≈ 2^44 for b=22
    if quantizer == 'floor':
        raw = a // M
    elif quantizer == 'halfup':
        raw = _halfup(a, int(M))
    else:
        raise ValueError(f"Unknown quantizer '{quantizer}'.")
    return _apply_endpoint(raw, int(M), endpoint)


# ---------------------------------------------------------------------------
# Symmetric tent map  —  R_T(k) = 2 * min(k, M-k)
# ---------------------------------------------------------------------------

def build_symmetric_tent(b: int, endpoint: str = 'sat') -> np.ndarray:
    """
    Integer symmetric tent map on S_b.

    Note: R_T is already integer-valued; floor and half-up coincide.

    Parameters
    ----------
    b        : bit width
    endpoint : 'sat' or 'wrap'

    Returns
    -------
    F : int64 array of length M
    """
    M = int(1 << b)
    k = np.arange(M, dtype=np.int64)
    raw = 2 * np.minimum(k, M - k)
    return _apply_endpoint(raw, M, endpoint)


# ---------------------------------------------------------------------------
# Skew-tent map  —  piecewise with integer peak position P
# ---------------------------------------------------------------------------

def build_skew_tent(b: int, P: int, endpoint: str = 'sat',
                    quantizer: str = 'floor') -> np.ndarray:
    """
    Integer skew-tent map on S_b with integer peak position P.

    Normalized peak: p = P / M, so P = round(p * M).

    Raw update:
        R_{S,P}(k) = floor(k*M / P)       for 0 <= k <= P
                     floor((M-k)*M / (M-P)) for P <  k <  M

    At k = P the left branch gives floor(P*M/P) = M, which requires
    endpoint handling.

    Parameters
    ----------
    b        : bit width
    P        : integer peak position in {1, ..., M-1}
    endpoint : 'sat' or 'wrap'
    quantizer: 'floor' or 'halfup'

    Returns
    -------
    F : int64 array of length M
    """
    M = int(1 << b)
    if not (1 <= P <= M - 1):
        raise ValueError(f"Peak P={P} out of range [1, {M-1}].")

    k = np.arange(M, dtype=np.int64)
    left = k <= P

    raw = np.empty(M, dtype=np.int64)
    kL = k[left]
    kR = k[~left]

    if quantizer == 'floor':
        raw[left]  = (kL * M) // P
        raw[~left] = ((M - kR) * M) // (M - P)
    elif quantizer == 'halfup':
        raw[left]  = _halfup(kL * M, P)
        raw[~left] = _halfup((M - kR) * M, M - P)
    else:
        raise ValueError(f"Unknown quantizer '{quantizer}'.")

    return _apply_endpoint(raw, M, endpoint)


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------

def dyadic_peak_positions(b: int, denominator: int):
    """
    Return integer peak positions for the dyadic grid p = j/denominator,
    j = 1, ..., denominator-1.

    All positions are exact integers because M = 2^b and
    denominator is a power of two (32, 64, or 128), so b >= log2(denominator).

    Parameters
    ----------
    b           : bit width (must satisfy 2^b % denominator == 0)
    denominator : 32, 64, or 128

    Returns
    -------
    peaks : list of int  — integer peak positions P = j*M//denominator
    js    : list of int  — numerators j
    """
    M = 1 << b
    if M % denominator != 0:
        raise ValueError(
            f"M=2^{b}={M} is not divisible by denominator={denominator}."
        )
    step = M // denominator
    peaks = [j * step for j in range(1, denominator)]
    js    = list(range(1, denominator))
    return peaks, js

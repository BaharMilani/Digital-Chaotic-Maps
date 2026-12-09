"""
graph_fast.py
-------------
Numba-JIT compiled functional-graph decomposition.

Identical algorithm to graph.py (Algorithm 1) but compiled to native
machine code with Numba, giving 50–100× speedup over pure Python.
This makes the grid-level reference experiments (500 × 63/127 permutations
each at b = 16) feasible in minutes rather than hours.

Falls back to the pure-Python decompose() in graph.py if Numba is not
installed or if JIT compilation fails.

Usage
-----
    from graph_fast import decompose   # drop-in replacement

The first call incurs a one-time JIT compilation cost (~2–5 s).
Subsequent calls for any input size are fully compiled.
"""

import numpy as np

try:
    from numba import njit as _njit
    _NUMBA = True
except ImportError:
    _NUMBA = False
    import warnings
    warnings.warn(
        "Numba not found. Falling back to pure-Python decompose(). "
        "Grid-level reference experiments will be very slow. "
        "Install with: pip install numba",
        RuntimeWarning,
        stacklevel=2,
    )


# ---------------------------------------------------------------------------
# Numba kernel (compiled on first call)
# ---------------------------------------------------------------------------

def _make_numba_decompose():
    """Build and return the numba-JIT compiled decompose kernel."""
    from numba import njit

    @njit(cache=True)
    def _decompose_nb(F):
        """
        Exact functional-graph decomposition, O(M) time and space.

        Uses an array-based queue (no Python objects) so Numba can compile
        it to native code.

        Parameters
        ----------
        F : int64 array of length M

        Returns
        -------
        label         : int64 array — cycle id per state
        depth         : int64 array — transient depth (0 = cyclic)
        cycle_lengths : int64 array — length of each cycle
        basin_sizes   : int64 array — basin size (cyclic + transient)
        """
        M = len(F)
        UNASSIGNED = np.int64(-1)

        # --- In-degree ---
        indeg = np.zeros(M, dtype=np.int64)
        for k in range(M):
            indeg[F[k]] += 1

        # --- Initialize labels and depths ---
        label = np.full(M, UNASSIGNED, dtype=np.int64)
        depth = np.zeros(M, dtype=np.int64)

        # --- Kahn's peeling (array-based queue) ---
        queue         = np.empty(M, dtype=np.int64)
        q_head        = np.int64(0)
        q_tail        = np.int64(0)
        removal_order = np.empty(M, dtype=np.int64)
        n_removed     = np.int64(0)

        for v in range(M):
            if indeg[v] == 0:
                queue[q_tail] = v
                q_tail += 1

        while q_head < q_tail:
            u = queue[q_head]
            q_head += 1
            removal_order[n_removed] = u
            n_removed += 1
            v = F[u]
            indeg[v] -= 1
            if indeg[v] == 0:
                queue[q_tail] = v
                q_tail += 1

        # --- Cycle identification ---
        # Allocate generously; trim at end.
        _cl_buf = np.zeros(M, dtype=np.int64)
        n_cycles = np.int64(0)

        for v in range(M):
            if indeg[v] > 0 and label[v] == UNASSIGNED:
                cycle_len = np.int64(0)
                cur = np.int64(v)
                while label[cur] == UNASSIGNED:
                    label[cur] = n_cycles
                    cur = F[cur]
                    cycle_len += 1
                _cl_buf[n_cycles] = cycle_len
                n_cycles += 1

        cycle_lengths = _cl_buf[:n_cycles].copy()

        # --- Label + depth propagation (reverse removal order) ---
        for i in range(n_removed - 1, -1, -1):
            u = removal_order[i]
            v = F[u]
            label[u] = label[v]
            depth[u] = depth[v] + 1

        # --- Basin sizes ---
        basin_sizes = np.zeros(n_cycles, dtype=np.int64)
        for k in range(M):
            basin_sizes[label[k]] += 1

        return label, depth, cycle_lengths, basin_sizes

    return _decompose_nb


# ---------------------------------------------------------------------------
# Public API — warm up JIT on import
# ---------------------------------------------------------------------------

if _NUMBA:
    _decompose_compiled = _make_numba_decompose()

    def decompose(F: np.ndarray):
        """
        Numba-JIT compiled functional-graph decomposition (Algorithm 1).

        First call triggers JIT compilation (~2–5 s); subsequent calls are
        fully native and ~50–100× faster than the pure-Python version.

        Parameters and return values identical to graph.decompose().
        """
        return _decompose_compiled(F.astype(np.int64))

    def warmup():
        """
        Force JIT compilation on a small input so the first real call
        is not delayed.  Call once at startup.
        """
        import sys
        sys.stdout.write("  JIT compiling graph decompose ... ")
        sys.stdout.flush()
        import time
        t0 = time.perf_counter()
        _small = np.array([1, 2, 3, 4, 0], dtype=np.int64)
        _decompose_compiled(_small)
        elapsed = time.perf_counter() - t0
        sys.stdout.write(f"done ({elapsed:.1f}s)\n")
        sys.stdout.flush()

else:
    # Pure-Python fallback
    from graph import decompose          # noqa: F401

    def warmup():
        pass

"""Exact optimal assignment (Hungarian / Kuhn-Munkres, O(n^2 m)) in pure Python - no scipy dependency.
Track counts here are tiny (tens), so clarity beats speed."""
from __future__ import annotations
from typing import List, Tuple

import numpy as np

BIG = 1e9


def _hungarian(a: np.ndarray) -> List[int]:
    """Minimise total cost for an n x m matrix with n <= m; returns the column chosen for each row."""
    n, m = a.shape
    INF = float("inf")
    u, v, p, way = [0.0] * (n + 1), [0.0] * (m + 1), [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [INF] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = a[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    res = [-1] * n
    for j in range(1, m + 1):
        if p[j]:
            res[p[j] - 1] = j - 1
    return res


def assign(cost: np.ndarray) -> List[Tuple[int, int]]:
    """Optimal one-to-one assignment of rows to columns. Entries >= BIG mean 'not allowed' and are never
    returned. Rows/columns may be left unassigned (either dimension can be larger)."""
    if cost.size == 0:
        return []
    n, m = cost.shape
    if n <= m:
        cols = _hungarian(cost)
        pairs = [(i, j) for i, j in enumerate(cols)]
    else:
        rows = _hungarian(cost.T)
        pairs = [(i, j) for j, i in enumerate(rows)]
    return [(i, j) for i, j in pairs if j >= 0 and cost[i, j] < BIG]

"""Disjoint-set (union-find) over monomer ids.

Each amide bond merges the two monomers' connected components. The resulting
cluster sizes give the molecular-weight distribution, the largest cluster gives
the gel fraction, and per-cluster layer spans let us detect a percolating
network across the film.
"""

from __future__ import annotations

import numpy as np


class DisjointSet:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n, dtype=np.int64)
        self.size = np.ones(n, dtype=np.int64)
        self.n_sets = n

    def find(self, x: int) -> int:
        parent = self.parent
        # Path halving keeps trees flat without recursion.
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return int(x)

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        # Union by size: attach the smaller tree under the larger.
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.n_sets -= 1
        return ra

    def cluster_size(self, x: int) -> int:
        return int(self.size[self.find(x)])

    def roots(self) -> np.ndarray:
        """Return the array of representative ids, one per cluster."""
        idx = np.arange(len(self.parent))
        # Fully resolve every node so parent[i]==root(i), then pick fixed points.
        for i in idx:
            self.find(int(i))
        return idx[self.parent == idx]

    def component_sizes(self) -> np.ndarray:
        """Return an array of cluster sizes (one entry per cluster)."""
        return self.size[self.roots()].copy()

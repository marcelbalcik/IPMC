import numpy as np

from ipmc.unionfind import DisjointSet


def test_basic_union_and_sizes():
    ds = DisjointSet(6)
    assert ds.n_sets == 6
    ds.union(0, 1)
    ds.union(1, 2)  # cluster {0,1,2}
    ds.union(3, 4)  # cluster {3,4}
    assert ds.n_sets == 3
    assert ds.cluster_size(0) == 3
    assert ds.cluster_size(2) == 3
    assert ds.cluster_size(3) == 2
    assert ds.cluster_size(5) == 1
    assert ds.find(0) == ds.find(2)
    assert ds.find(0) != ds.find(5)


def test_component_sizes_sum_to_n():
    ds = DisjointSet(10)
    for a, b in [(0, 1), (1, 2), (2, 3), (5, 6), (8, 9)]:
        ds.union(a, b)
    sizes = ds.component_sizes()
    assert int(sizes.sum()) == 10
    assert sorted(sizes.tolist()) == [1, 1, 2, 2, 4]


def test_idempotent_union():
    ds = DisjointSet(3)
    ds.union(0, 1)
    n_before = ds.n_sets
    ds.union(0, 1)
    assert ds.n_sets == n_before

import numpy as np

from ipmc.indexedset import IndexedSet


def test_add_discard_membership():
    s = IndexedSet()
    for x in [3, 1, 4, 1, 5]:
        s.add(x)
    assert len(s) == 4  # duplicate 1 ignored
    assert 4 in s and 2 not in s
    s.discard(4)
    assert 4 not in s and len(s) == 3
    s.discard(999)  # no-op
    assert len(s) == 3


def test_pop_random_removes():
    rng = np.random.default_rng(0)
    s = IndexedSet()
    for x in range(20):
        s.add(x)
    seen = set()
    while len(s):
        seen.add(s.pop_random(rng))
    assert seen == set(range(20))


def test_random_is_member_and_nondestructive():
    rng = np.random.default_rng(1)
    s = IndexedSet()
    for x in [10, 20, 30]:
        s.add(x)
    for _ in range(50):
        assert s.random(rng) in {10, 20, 30}
    assert len(s) == 3


def test_uniformity_of_pop_random():
    rng = np.random.default_rng(2)
    counts = {0: 0, 1: 0, 2: 0}
    trials = 30000
    for _ in range(trials):
        s = IndexedSet()
        for x in range(3):
            s.add(x)
        counts[s.pop_random(rng)] += 1
    for c in counts.values():
        assert abs(c / trials - 1 / 3) < 0.02

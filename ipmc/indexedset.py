"""An O(1) insert / remove / random-access set of integer ids.

The kMC engine repeatedly needs to (a) draw a uniformly random member of a
population (e.g. a free amine-bearing monomer in a given layer) and (b) remove a
*specific* member when its state changes. A plain ``set`` gives O(1) membership
but no O(1) uniform sampling; a ``list`` gives O(1) sampling but O(n) removal of
a specific element. ``IndexedSet`` gets both by storing items in a dense array
together with a map from item -> array position, and removing via swap-with-last.
"""

from __future__ import annotations

from typing import Iterator


class IndexedSet:
    __slots__ = ("_items", "_pos")

    def __init__(self) -> None:
        self._items: list[int] = []
        self._pos: dict[int, int] = {}

    def add(self, x: int) -> None:
        if x in self._pos:
            return
        self._pos[x] = len(self._items)
        self._items.append(x)

    def discard(self, x: int) -> None:
        pos = self._pos
        i = pos.pop(x, -1)
        if i < 0:
            return
        items = self._items
        last = items.pop()
        if last != x:
            items[i] = last
            pos[last] = i

    def random(self, rng) -> int:
        """Return a uniformly random member without removing it."""
        return self._items[rng.integers(len(self._items))]

    def pop_random(self, rng) -> int:
        """Remove and return a uniformly random member."""
        items = self._items
        i = int(rng.integers(len(items)))
        x = items[i]
        last = items.pop()
        if i < len(items):  # x was not the last element
            items[i] = last
            self._pos[last] = i
        del self._pos[x]
        return x

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, x: int) -> bool:
        return x in self._pos

    def __iter__(self) -> Iterator[int]:
        return iter(self._items)

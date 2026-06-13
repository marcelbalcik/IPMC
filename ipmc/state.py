"""The mutable simulation state and the elementary kMC events that act on it.

Representation
--------------
Every monomer is an explicit agent with an id ``0..N-1`` and per-monomer arrays:

* ``mtype``     : MPD (0) or TMC (1)
* ``layer``     : which layer the monomer currently occupies
* ``n_reacted`` : number of reacted groups (substitution class). For MPD this is
                  amides only; for TMC it is amides + hydrolyses.
* ``n_hyd``     : number of hydrolysed acyl groups (TMC only)
* ``bonded``    : whether the monomer has at least one amide bond (i.e. is part
                  of a multi-monomer molecule)

Connectivity is tracked in a union-find structure (each amide bond unions two
monomers), giving cluster sizes for the molecular-weight distribution.

Per-layer occupancy is tracked with ``IndexedSet`` populations so propensities
are O(1) to evaluate and reactants are O(1) to sample:

* ``mpd_by_class[L][s]`` : MPD ids in layer L with s reacted amines (s in 0,1).
                           Class 0 == the mobile (unbonded) MPD population.
* ``tmc_by_class[L][s]`` : TMC ids in layer L with s reacted groups (s in 0,1,2).
* ``mobile_tmc[L]``      : unbonded TMC ids in layer L (may span hydrolysis
                           classes, since hydrolysis advances the class without
                           bonding).

The reactivity-weighted free-group counts (``amine_eff`` / ``acyl_eff``) factor
the substitution effects into a single per-layer scalar, so the amidation
propensity is just ``c_amidation * amine_eff(L) * acyl_eff(L)``.
"""

from __future__ import annotations

import math

import numpy as np

from .config import Config
from .indexedset import IndexedSet
from .species import (
    MPD,
    TMC,
    F_AMINE,
    F_ACYL,
    MOLECULES_PER_NM3_PER_MOLAR,
)
from .unionfind import DisjointSet


def weighted_choice(weights: list[float], rng) -> int:
    """Return an index in ``range(len(weights))`` with probability proportional
    to the (non-negative) weights. ``sum(weights)`` is assumed > 0."""
    total = 0.0
    for w in weights:
        total += w
    r = rng.random() * total
    c = 0.0
    for i, w in enumerate(weights):
        c += w
        if r < c:
            return i
    return len(weights) - 1


class SystemState:
    def __init__(self, config: Config, rng) -> None:
        config.validate()
        self.config = config
        self.rng = rng

        g = config.geometry
        self.n_layers = g.n_layers
        self.i_int = g.n_aqueous_layers  # index of first organic layer
        self.dx = g.layer_thickness_nm
        self.volume_nm3 = g.layer_volume_nm3

        # --- build the initial monomer population -------------------------- #
        conv = MOLECULES_PER_NM3_PER_MOLAR * self.volume_nm3
        n_mpd_per_aq = max(0, round(config.initial.c_mpd_aqueous_M * conv))
        n_tmc_per_org = max(0, round(config.initial.c_tmc_organic_M * conv))

        types: list[int] = []
        layers: list[int] = []
        for L in range(self.i_int):
            types.extend([MPD] * n_mpd_per_aq)
            layers.extend([L] * n_mpd_per_aq)
        for L in range(self.i_int, self.n_layers):
            types.extend([TMC] * n_tmc_per_org)
            layers.extend([L] * n_tmc_per_org)

        n = len(types)
        self.N = n
        self.mtype = np.array(types, dtype=np.int8)
        self.layer = np.array(layers, dtype=np.int32)
        self.n_reacted = np.zeros(n, dtype=np.int8)
        self.n_hyd = np.zeros(n, dtype=np.int8)
        self.bonded = np.zeros(n, dtype=bool)
        self.ds = DisjointSet(n)

        self.N_mpd = int(np.count_nonzero(self.mtype == MPD))
        self.N_tmc = n - self.N_mpd

        # --- per-layer occupancy populations ------------------------------ #
        self.mpd_by_class = [[IndexedSet() for _ in range(F_AMINE)] for _ in range(self.n_layers)]
        self.tmc_by_class = [[IndexedSet() for _ in range(F_ACYL)] for _ in range(self.n_layers)]
        self.mobile_tmc = [IndexedSet() for _ in range(self.n_layers)]
        for i in range(n):
            L = int(self.layer[i])
            if self.mtype[i] == MPD:
                self.mpd_by_class[L][0].add(i)
            else:
                self.tmc_by_class[L][0].add(i)
                self.mobile_tmc[L].add(i)

        # bonded-monomer count per layer drives the diffusion throttle (phi).
        self.bonded_count = np.zeros(self.n_layers, dtype=np.int64)
        counts = np.bincount(self.layer, minlength=self.n_layers)
        self.phi_ref = float(max(1, counts.max()))

        # --- substitution-factor lookups --------------------------------- #
        c = config.chemistry
        self.fa = list(c.amine_substitution_factors)  # length 2
        self.fc = list(c.acyl_substitution_factors)  # length 3
        self.fch = list(c.hydrolysis_substitution_factors)  # length 3

        # --- global reaction counters ------------------------------------ #
        self.n_amide = 0
        self.n_hydrolyzed = 0

    # ====================================================================== #
    # Reactivity-weighted free-group accessors (per layer)
    # ====================================================================== #
    def amine_eff(self, L: int) -> float:
        m = self.mpd_by_class[L]
        # MPD in class s has (F_AMINE - s) free amines, each weighted by fa[s].
        return self.fa[0] * 2.0 * len(m[0]) + self.fa[1] * 1.0 * len(m[1])

    def acyl_eff(self, L: int) -> float:
        t = self.tmc_by_class[L]
        return (
            self.fc[0] * 3.0 * len(t[0])
            + self.fc[1] * 2.0 * len(t[1])
            + self.fc[2] * 1.0 * len(t[2])
        )

    def acyl_eff_hyd(self, L: int) -> float:
        t = self.tmc_by_class[L]
        return (
            self.fch[0] * 3.0 * len(t[0])
            + self.fch[1] * 2.0 * len(t[1])
            + self.fch[2] * 1.0 * len(t[2])
        )

    def throttle(self, L: int) -> float:
        """Diffusive transmissibility into layer L (1 -> open, ->0 dense film)."""
        return math.exp(-self.config.transport.film_resistance_beta
                        * self.bonded_count[L] / self.phi_ref)

    def n_mobile_mpd(self, L: int) -> int:
        return len(self.mpd_by_class[L][0])

    def n_mobile_tmc(self, L: int) -> int:
        return len(self.mobile_tmc[L])

    # ====================================================================== #
    # Elementary events. Each returns nothing; the engine refreshes the
    # affected layers' propensities afterwards.
    # ====================================================================== #
    def do_amidation(self, L: int) -> None:
        rng = self.rng
        # pick the amine substitution class, then a specific MPD
        wa = [self.fa[0] * 2.0 * len(self.mpd_by_class[L][0]),
              self.fa[1] * 1.0 * len(self.mpd_by_class[L][1])]
        sa = weighted_choice(wa, rng)
        i = self.mpd_by_class[L][sa].random(rng)
        # pick the acyl substitution class, then a specific TMC
        wc = [self.fc[0] * 3.0 * len(self.tmc_by_class[L][0]),
              self.fc[1] * 2.0 * len(self.tmc_by_class[L][1]),
              self.fc[2] * 1.0 * len(self.tmc_by_class[L][2])]
        sc = weighted_choice(wc, rng)
        j = self.tmc_by_class[L][sc].random(rng)

        # advance MPD i (amide reaction => +1 reacted)
        self.mpd_by_class[L][sa].discard(i)
        self.n_reacted[i] += 1
        if self.n_reacted[i] < F_AMINE:
            self.mpd_by_class[L][self.n_reacted[i]].add(i)
        if not self.bonded[i]:
            self.bonded[i] = True
            self.bonded_count[L] += 1

        # advance TMC j
        self.tmc_by_class[L][sc].discard(j)
        self.n_reacted[j] += 1
        if self.n_reacted[j] < F_ACYL:
            self.tmc_by_class[L][self.n_reacted[j]].add(j)
        if not self.bonded[j]:
            self.bonded[j] = True
            self.bonded_count[L] += 1
            self.mobile_tmc[L].discard(j)

        self.ds.union(i, j)
        self.n_amide += 1

    def do_hydrolysis(self, L: int) -> None:
        rng = self.rng
        wc = [self.fch[0] * 3.0 * len(self.tmc_by_class[L][0]),
              self.fch[1] * 2.0 * len(self.tmc_by_class[L][1]),
              self.fch[2] * 1.0 * len(self.tmc_by_class[L][2])]
        sc = weighted_choice(wc, rng)
        j = self.tmc_by_class[L][sc].random(rng)

        self.tmc_by_class[L][sc].discard(j)
        self.n_reacted[j] += 1
        self.n_hyd[j] += 1
        if self.n_reacted[j] < F_ACYL:
            self.tmc_by_class[L][self.n_reacted[j]].add(j)
        # hydrolysis forms no bond: an unbonded TMC stays mobile.
        self.n_hydrolyzed += 1

    def do_diffuse_mpd(self, L: int, dest: int) -> None:
        # Mobile MPD are exactly the unbonded (class-0) MPD.
        i = self.mpd_by_class[L][0].pop_random(self.rng)
        self.mpd_by_class[dest][0].add(i)
        self.layer[i] = dest

    def do_diffuse_tmc(self, L: int, dest: int) -> None:
        j = self.mobile_tmc[L].pop_random(self.rng)
        sc = int(self.n_reacted[j])
        # A fully-reacted-but-unbonded TMC (all three groups hydrolysed) is
        # still a mobile small molecule, but it is no longer in any class set.
        if sc < F_ACYL:
            self.tmc_by_class[L][sc].discard(j)
            self.tmc_by_class[dest][sc].add(j)
        self.mobile_tmc[dest].add(j)
        self.layer[j] = dest

    # ====================================================================== #
    # Invariant checking (used by tests and optional runtime assertions)
    # ====================================================================== #
    def validate_invariants(self) -> None:
        # amide bonds == reacted amines on MPD
        amide_on_mpd = int(self.n_reacted[self.mtype == MPD].sum())
        assert amide_on_mpd == self.n_amide, (amide_on_mpd, self.n_amide)
        # reacted TMC groups == amides on TMC + hydrolyses
        reacted_tmc = int(self.n_reacted[self.mtype == TMC].sum())
        hyd_tmc = int(self.n_hyd[self.mtype == TMC].sum())
        assert reacted_tmc == self.n_amide + hyd_tmc, (reacted_tmc, self.n_amide, hyd_tmc)
        assert hyd_tmc == self.n_hydrolyzed
        # cluster sizes sum to N
        assert int(self.ds.component_sizes().sum()) == self.N
        # occupancy populations are consistent with monomer arrays
        for L in range(self.n_layers):
            for s in range(F_AMINE):
                for i in self.mpd_by_class[L][s]:
                    assert self.mtype[i] == MPD and self.layer[i] == L and self.n_reacted[i] == s
            for s in range(F_ACYL):
                for j in self.tmc_by_class[L][s]:
                    assert self.mtype[j] == TMC and self.layer[j] == L and self.n_reacted[j] == s
            for j in self.mobile_tmc[L]:
                assert self.mtype[j] == TMC and self.layer[j] == L and not self.bonded[j]

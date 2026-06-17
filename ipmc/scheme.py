"""Declarative reaction scheme: chemistry as data, in the spirit of mcPolymer.

Instead of hard-coding the reactions, the engine consumes a list of reaction
channels, each carrying its *own* explicit rate coefficient. This mirrors
mcPolymer's reaction-template philosophy (e.g. ``P(n) + M --k--> P(n+1)``) and
the unequal-reactivity treatment of step-growth polymerization, where the 1st,
2nd and 3rd acyl group of a TMC react with distinct coefficients k1, k2, k3.

Channel families
----------------
* :class:`Amidation`  ``amine + acyl{s} --k--> amide`` (forms a bond)
* :class:`Hydrolysis` ``acyl{s} + H2O --k--> COOH``    (no bond)
* :class:`Hop`        ``X --k_hop--> X@adjacent``       (diffusion between layers)

Rate coefficients may be given directly or via an Arrhenius form; see
:class:`RateCoefficient`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

R_GAS = 8.314462618  # J mol^-1 K^-1


@dataclass
class RateCoefficient:
    """A rate coefficient, given as a value or an Arrhenius pair.

    ``value`` is used directly if ``A`` is None; otherwise
    ``k = A * exp(-Ea / (R*T))`` with ``Ea`` in J/mol. Units are whatever the
    channel expects (L mol^-1 s^-1 for bimolecular amidation, s^-1 for
    first-order hydrolysis, nm^2 s^-1 as a diffusivity for hops).
    """

    value: float = 0.0
    A: float | None = None       # Arrhenius pre-exponential factor
    Ea: float = 0.0              # activation energy, J/mol

    def at(self, temperature_K: float) -> float:
        if self.A is None:
            return self.value
        return self.A * math.exp(-self.Ea / (R_GAS * temperature_K))

    @classmethod
    def parse(cls, spec) -> "RateCoefficient":
        """Accept a float, or a dict {value:..} / {A:.., Ea:..}."""
        if isinstance(spec, (int, float)):
            return cls(value=float(spec))
        if isinstance(spec, dict):
            if spec.get("A") is not None:
                return cls(A=float(spec["A"]), Ea=float(spec.get("Ea", 0.0)))
            return cls(value=float(spec.get("value", 0.0)))
        raise TypeError(f"cannot parse rate coefficient from {spec!r}")


@dataclass
class Amidation:
    """``amine{sa} + acyl{sc} --k--> amide`` for a given substitution pair.

    The default scheme resolves only the acyl state (k per sc); the amine state
    ``sa`` defaults to "any". Provide multiple Amidation channels to give every
    (sa, sc) combination its own coefficient if desired.
    """

    acyl_state: int                      # sc in {0,1,2}
    k: RateCoefficient
    amine_state: int | None = None       # sa in {0,1}; None = any amine
    kind: Literal["amidation"] = "amidation"


@dataclass
class Hydrolysis:
    """``acyl{sc} + H2O --k--> COOH`` (pseudo-first-order; water modulated per layer)."""

    acyl_state: int
    k: RateCoefficient
    kind: Literal["hydrolysis"] = "hydrolysis"


@dataclass
class Hop:
    """``X --k_hop--> X@adjacent`` diffusion between adjacent control volumes.

    ``k`` carries the diffusivity D (nm^2/s); the hop rate is D/dx^2.
    ``partition`` scales the aqueous->organic crossing (0 forbids crossing).
    ``crowding`` selects how the destination's local conversion throttles the
    hop -- the rate-coefficient form of self-limiting growth.
    """

    species: Literal["MPD", "TMC"]
    k: RateCoefficient                   # value is the diffusivity D (nm^2/s)
    partition: float = 1.0
    crowding: Literal["none", "free_volume", "exp"] = "free_volume"
    crowding_beta: float = 4.0           # only used when crowding == "exp"
    kind: Literal["hop"] = "hop"


@dataclass
class ReactionScheme:
    """A complete, rate-coefficient-based description of the chemistry."""

    temperature_K: float = 298.15
    amidation: list[Amidation] = field(default_factory=list)
    hydrolysis: list[Hydrolysis] = field(default_factory=list)
    hops: list[Hop] = field(default_factory=list)

    # -- convenience accessors evaluated at the scheme temperature -------- #
    def k_amidation(self) -> list[float]:
        """Return [k(sc=0), k(sc=1), k(sc=2)] in L mol^-1 s^-1."""
        ks = [0.0, 0.0, 0.0]
        for ch in self.amidation:
            ks[ch.acyl_state] = ch.k.at(self.temperature_K)
        return ks

    def k_hydrolysis(self) -> list[float]:
        ks = [0.0, 0.0, 0.0]
        for ch in self.hydrolysis:
            ks[ch.acyl_state] = ch.k.at(self.temperature_K)
        return ks

    def diffusivity(self, species: str) -> float:
        for h in self.hops:
            if h.species == species:
                return h.k.at(self.temperature_K)
        return 0.0

    def hop(self, species: str) -> Hop | None:
        for h in self.hops:
            if h.species == species:
                return h
        return None

    # -- (de)serialization ---------------------------------------------- #
    @classmethod
    def from_dict(cls, d: dict) -> "ReactionScheme":
        sch = cls(temperature_K=float(d.get("temperature_K", 298.15)))
        for a in d.get("amidation", []):
            sch.amidation.append(Amidation(
                acyl_state=int(a["acyl_state"]),
                amine_state=a.get("amine_state"),
                k=RateCoefficient.parse(a["k"]),
            ))
        for h in d.get("hydrolysis", []):
            sch.hydrolysis.append(Hydrolysis(
                acyl_state=int(h["acyl_state"]),
                k=RateCoefficient.parse(h["k"]),
            ))
        for hp in d.get("hops", []):
            sch.hops.append(Hop(
                species=hp["species"],
                k=RateCoefficient.parse(hp["k"]),
                partition=float(hp.get("partition", 1.0)),
                crowding=hp.get("crowding", "free_volume"),
                crowding_beta=float(hp.get("crowding_beta", 4.0)),
            ))
        return sch

    def validate(self) -> None:
        seen = {ch.acyl_state for ch in self.amidation}
        if seen != {0, 1, 2}:
            raise ValueError(
                f"amidation must define acyl_state 0,1,2; got {sorted(seen)}")
        if {ch.acyl_state for ch in self.hydrolysis} - {0, 1, 2}:
            raise ValueError("hydrolysis acyl_state must be in 0,1,2")
        if {h.species for h in self.hops} - {"MPD", "TMC"}:
            raise ValueError("hops must be for species MPD or TMC")

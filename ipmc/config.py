"""Configuration for an IPMC simulation.

The chemistry lives in a :class:`~ipmc.scheme.ReactionScheme` -- a declarative
list of reactions, each with its own explicit rate coefficient, in the spirit of
mcPolymer's reaction-template model files. Geometry, initial loading and run
control are plain dataclasses with MPD-TMC defaults.

Units convention
----------------
* length        : nanometre (nm)
* time          : second (s)
* concentration : molar (mol/L)
* amidation k   : L mol^-1 s^-1 (per reactive-group pair)
* hydrolysis k  : s^-1 (pseudo-first-order; water in excess)
* diffusivity D : nm^2 s^-1
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

import yaml

from .scheme import (
    Amidation,
    Hop,
    Hydrolysis,
    RateCoefficient,
    ReactionScheme,
)


@dataclass
class GeometryConfig:
    """1D layer stack across the liquid-liquid interface.

    Layers ``[0, n_aqueous_layers)`` form the aqueous phase (loaded with the
    amine monomer); layers ``[n_aqueous_layers, n_layers)`` form the organic
    phase (loaded with the acyl monomer). The interface sits between layer
    ``n_aqueous_layers - 1`` and ``n_aqueous_layers``.
    """

    n_layers: int = 34
    n_aqueous_layers: int = 4
    layer_thickness_nm: float = 2.0
    area_nm2: float = 450.0

    @property
    def layer_volume_nm3(self) -> float:
        return self.layer_thickness_nm * self.area_nm2


@dataclass
class InitialConfig:
    """Initial monomer loading (converted to integer counts per layer)."""

    c_mpd_aqueous_M: float = 1.0
    c_tmc_organic_M: float = 0.4


@dataclass
class RunConfig:
    t_end_s: float = 16.0
    max_events: int = 4_000_000
    seed: int = 0
    n_record: int = 60
    log_time: bool = True  # space recording samples logarithmically in time


def default_scheme() -> ReactionScheme:
    """The default MPD-TMC scheme with explicit per-state rate coefficients.

    Amidation uses unequal reactivity k1 > k2 > k3 as successive acyl groups on a
    TMC react; hydrolysis follows the same ordering. Diffusion hops carry the
    monomer diffusivities, with MPD partitioning across the interface and TMC
    confined to the organic phase. Self-limiting growth comes from the
    free-volume crowding term on the hops.
    """
    return ReactionScheme(
        temperature_K=298.15,
        amidation=[
            Amidation(acyl_state=0, k=RateCoefficient(value=4000.0)),
            Amidation(acyl_state=1, k=RateCoefficient(value=2000.0)),
            Amidation(acyl_state=2, k=RateCoefficient(value=800.0)),
        ],
        hydrolysis=[
            Hydrolysis(acyl_state=0, k=RateCoefficient(value=0.5)),
            Hydrolysis(acyl_state=1, k=RateCoefficient(value=0.25)),
            Hydrolysis(acyl_state=2, k=RateCoefficient(value=0.1)),
        ],
        hops=[
            Hop(species="MPD", k=RateCoefficient(value=140.0),
                partition=0.6, crowding="exp", crowding_beta=0.5),
            Hop(species="TMC", k=RateCoefficient(value=15.0),
                partition=0.0, crowding="exp", crowding_beta=0.5),
        ],
    )


def reduced_scheme(
    k_amidation: float = 4000.0,
    substitution: float = 0.5,
    k_hydrolysis: float = 0.5,
    *,
    d_mpd: float = 140.0,
    d_tmc: float = 15.0,
    partition_mpd: float = 0.6,
    beta: float = 0.5,
    crowding: str = "exp",
    temperature_K: float = 298.15,
) -> ReactionScheme:
    """Build a full scheme from a minimal, *identifiable* parameter set.

    The six substitution-resolved coefficients collapse to two base rates and a
    single negative-substitution factor ``rho = substitution`` (the standard
    step-growth reduction)::

        amidation  k_s  = k_amidation  * rho**s     (s = 0, 1, 2)
        hydrolysis kh_s = k_hydrolysis * rho**s

    So the chemistry is just ``(k_amidation, substitution, k_hydrolysis)``, and
    the transport (``d_mpd, d_tmc, partition_mpd, beta``) is normally *fixed*
    from literature. For fitting XPS(t) the realistically identifiable knobs are
    ``substitution`` (crosslink degree) and ``k_hydrolysis`` (amide:COOH);
    ``k_amidation`` is the timescale and ``beta`` needs thickness data.
    """
    rho = substitution
    return ReactionScheme(
        temperature_K=temperature_K,
        amidation=[Amidation(acyl_state=s, k=RateCoefficient(value=k_amidation * rho ** s))
                   for s in (0, 1, 2)],
        hydrolysis=[Hydrolysis(acyl_state=s, k=RateCoefficient(value=k_hydrolysis * rho ** s))
                    for s in (0, 1, 2)],
        hops=[
            Hop(species="MPD", k=RateCoefficient(value=d_mpd),
                partition=partition_mpd, crowding=crowding, crowding_beta=beta),
            Hop(species="TMC", k=RateCoefficient(value=d_tmc),
                partition=0.0, crowding=crowding, crowding_beta=beta),
        ],
    )


@dataclass
class Config:
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    scheme: ReactionScheme = field(default_factory=default_scheme)
    initial: InitialConfig = field(default_factory=InitialConfig)
    run: RunConfig = field(default_factory=RunConfig)
    # environment knobs that are not reactions themselves
    water_fraction_organic: float = 0.05  # residual water for organic hydrolysis
    mobile_cluster_max: int = 1  # only clusters this size or smaller diffuse

    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: str) -> None:
        with open(path, "w") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        scheme_d = d.get("scheme")
        scheme = ReactionScheme.from_dict(scheme_d) if scheme_d else default_scheme()
        return cls(
            geometry=GeometryConfig(**d.get("geometry", {})),
            scheme=scheme,
            initial=InitialConfig(**d.get("initial", {})),
            run=RunConfig(**d.get("run", {})),
            water_fraction_organic=float(d.get("water_fraction_organic", 0.05)),
            mobile_cluster_max=int(d.get("mobile_cluster_max", 1)),
        )

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path) as fh:
            d = yaml.safe_load(fh) or {}
        return cls.from_dict(d)

    def validate(self) -> None:
        g = self.geometry
        if not (0 < g.n_aqueous_layers < g.n_layers):
            raise ValueError(
                "n_aqueous_layers must satisfy 0 < n_aqueous_layers < n_layers"
            )
        if g.layer_thickness_nm <= 0 or g.area_nm2 <= 0:
            raise ValueError("layer geometry must be positive")
        self.scheme.validate()

"""Configuration objects for an IPMC simulation.

All physical parameters live here as plain dataclasses with sensible MPD-TMC
defaults, so a simulation can be constructed with ``Config()`` and run out of
the box, or loaded/overridden from a YAML file.

Units convention
----------------
* length      : nanometre (nm)
* time        : second (s)
* concentration: molar (mol/L)
* amidation rate constant k_amidation : L mol^-1 s^-1 (per reactive-group pair)
* hydrolysis rate constant k_hydrolysis: s^-1 (pseudo-first-order; water in excess)
* diffusivity : nm^2 s^-1
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

import yaml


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
class ChemistryConfig:
    """Reaction kinetics.

    ``acyl_substitution_factors[s]`` multiplies the reactivity of a remaining
    acyl group on a TMC that already has ``s`` reacted groups (negative
    substitution effect: reactivity drops as the monomer is consumed).
    ``amine_substitution_factors[s]`` does the same for an MPD with ``s``
    reacted amines. ``hydrolysis_substitution_factors`` is the analogue for the
    hydrolysis side reaction.
    """

    k_amidation: float = 4000.0  # L mol^-1 s^-1
    k_hydrolysis: float = 0.5  # s^-1 (modulated by local water fraction)
    amine_substitution_factors: list[float] = field(default_factory=lambda: [1.0, 0.7])
    acyl_substitution_factors: list[float] = field(default_factory=lambda: [1.0, 0.5, 0.2])
    hydrolysis_substitution_factors: list[float] = field(
        default_factory=lambda: [1.0, 0.5, 0.2]
    )


@dataclass
class TransportConfig:
    """Diffusion and partitioning.

    ``partition_mpd`` is the organic/aqueous partition coefficient of the amine
    monomer: it scales the hop rate for crossing from the aqueous into the
    organic phase. ``film_resistance_beta`` controls how strongly a densifying
    (bonded) layer throttles diffusion into it -- the mechanism behind
    self-limiting film growth. ``water_fraction_organic`` sets the residual
    water available for hydrolysis on the organic side.

    Note: realistic monomer diffusivities (~1e9 nm^2/s) make pure SSA
    diffusion-dominated and intractable; the defaults use reduced *effective*
    diffusivities that keep the reaction/diffusion (Damkohler) balance in a
    tractable, illustrative regime. See docs/theory.md.
    """

    d_mpd_nm2_s: float = 140.0
    d_tmc_nm2_s: float = 15.0
    partition_mpd: float = 0.6
    film_resistance_beta: float = 0.5
    water_fraction_organic: float = 0.05
    # Only monomers in clusters at or below this size diffuse; larger
    # (networked) species are treated as immobile.
    mobile_cluster_max: int = 1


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


@dataclass
class Config:
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    chemistry: ChemistryConfig = field(default_factory=ChemistryConfig)
    transport: TransportConfig = field(default_factory=TransportConfig)
    initial: InitialConfig = field(default_factory=InitialConfig)
    run: RunConfig = field(default_factory=RunConfig)

    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: str) -> None:
        with open(path, "w") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        return cls(
            geometry=GeometryConfig(**d.get("geometry", {})),
            chemistry=ChemistryConfig(**d.get("chemistry", {})),
            transport=TransportConfig(**d.get("transport", {})),
            initial=InitialConfig(**d.get("initial", {})),
            run=RunConfig(**d.get("run", {})),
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
        if len(self.chemistry.acyl_substitution_factors) != 3:
            raise ValueError("acyl_substitution_factors must have length 3 (TMC)")
        if len(self.chemistry.amine_substitution_factors) != 2:
            raise ValueError("amine_substitution_factors must have length 2 (MPD)")
        if len(self.chemistry.hydrolysis_substitution_factors) != 3:
            raise ValueError("hydrolysis_substitution_factors must have length 3")

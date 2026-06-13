"""IPMC - Interfacial Polymerization Monte Carlo.

A spatially-resolved kinetic Monte Carlo (kMC) engine for interfacial
polycondensation, designed for systems such as the m-phenylenediamine (MPD) /
trimesoyl chloride (TMC) reaction used to form polyamide thin-film composite
membranes.

The engine combines a layer-resolved reaction-diffusion master equation
(Gillespie SSA per layer + diffusive hops between layers) with an explicit
molecular-connectivity graph, so it can report both spatial profiles
(film thickness, conversion) and topological observables (molecular-weight
distribution, crosslink density, gelation).
"""

from .config import (
    Config,
    GeometryConfig,
    ChemistryConfig,
    TransportConfig,
    InitialConfig,
    RunConfig,
)
from .engine import Simulation, run_simulation

__all__ = [
    "Config",
    "GeometryConfig",
    "ChemistryConfig",
    "TransportConfig",
    "InitialConfig",
    "RunConfig",
    "Simulation",
    "run_simulation",
]

__version__ = "0.1.0"

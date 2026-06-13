"""Pure functions that compute observables from a :class:`SystemState`.

These are deliberately stateless so they can be applied either live during a run
(via the recorder) or post-hoc to a saved state.
"""

from __future__ import annotations

import numpy as np

from .species import MPD, TMC, F_AMINE, F_ACYL, M_MPD, M_TMC, M_HCL
from .state import SystemState


def amine_conversion(s: SystemState) -> float:
    """Fraction of amine groups that have reacted."""
    total = F_AMINE * s.N_mpd
    return s.n_amide / total if total else 0.0


def acyl_conversion(s: SystemState) -> float:
    """Fraction of acyl-chloride groups consumed (amide + hydrolysis)."""
    total = F_ACYL * s.N_tmc
    return (s.n_amide + s.n_hydrolyzed) / total if total else 0.0


def acyl_amide_fraction(s: SystemState) -> float:
    """Fraction of acyl groups converted to amide (productive crosslinking)."""
    total = F_ACYL * s.N_tmc
    return s.n_amide / total if total else 0.0


def hydrolysis_fraction(s: SystemState) -> float:
    total = F_ACYL * s.N_tmc
    return s.n_hydrolyzed / total if total else 0.0


def crosslink_density(s: SystemState) -> float:
    """Fraction of TMC nodes that are full (3 amide) crosslinks.

    A TMC contributes to network crosslinking through its *amide* bonds; the
    number of amides on a TMC is ``n_reacted - n_hyd``. A node with all three
    groups bonded as amides is a fully-connected crosslink.
    """
    if s.N_tmc == 0:
        return 0.0
    is_tmc = s.mtype == TMC
    amides = (s.n_reacted - s.n_hyd)[is_tmc]
    return float(np.count_nonzero(amides >= 3)) / s.N_tmc


def mean_amides_per_tmc(s: SystemState) -> float:
    if s.N_tmc == 0:
        return 0.0
    is_tmc = s.mtype == TMC
    return float((s.n_reacted - s.n_hyd)[is_tmc].mean())


def density_profile(s: SystemState) -> np.ndarray:
    """Bonded-monomer count per layer (proxy for film material density)."""
    return s.bonded_count.copy()


def crosslink_profile(s: SystemState) -> np.ndarray:
    """Count of full (3-amide) TMC crosslinks per layer."""
    prof = np.zeros(s.n_layers, dtype=np.int64)
    is_tmc = s.mtype == TMC
    amides = s.n_reacted - s.n_hyd
    mask = is_tmc & (amides >= 3)
    if mask.any():
        np.add.at(prof, s.layer[mask], 1)
    return prof


def film_thickness_nm(s: SystemState, threshold_frac: float = 0.05) -> float:
    """Thickness of the contiguous reacted film growing from the interface.

    A layer counts as "film" if its bonded-monomer count exceeds
    ``threshold_frac`` of the layer packing reference. Thickness is the span of
    film layers measured from the interface outward into the organic phase.
    """
    thr = threshold_frac * s.phi_ref
    is_film = s.bonded_count > thr
    if not is_film.any():
        return 0.0
    idx = np.where(is_film)[0]
    return (idx.max() - idx.min() + 1) * s.dx


def largest_cluster_fraction(s: SystemState) -> float:
    sizes = s.ds.component_sizes()
    if sizes.size == 0:
        return 0.0
    return float(sizes.max()) / s.N


def molecular_weight_distribution(s: SystemState):
    """Return ``(sizes, masses, weights, Mn, Mw, dispersity)``.

    ``sizes``  : monomer counts of each molecule (one entry per cluster)
    ``masses`` : molar mass of each molecule (g/mol)
    ``weights``: number of molecules at each (size, mass) entry (all ones here;
                 kept for API symmetry / downstream histogramming)
    ``Mn``, ``Mw`` : number- and weight-average molar mass
    ``dispersity`` : Mw / Mn
    """
    roots = s.ds.roots()
    sizes = s.ds.size[roots].astype(np.int64)

    # molar mass per cluster: sum of constituent monomer masses minus HCl lost
    # per amide bond. Bonds within a cluster = (#monomers - 1) for a tree; the
    # network has cycles, so use the true amide count attributed per monomer.
    is_mpd = s.mtype == MPD
    monomer_mass = np.where(is_mpd, M_MPD, M_TMC)
    amides_per_monomer = np.where(is_mpd, s.n_reacted, s.n_reacted - s.n_hyd)

    # accumulate mass and amide-endpoints per cluster root
    parent = s.ds.parent
    cluster_mass = np.zeros(s.N, dtype=np.float64)
    cluster_amide_ends = np.zeros(s.N, dtype=np.float64)
    np.add.at(cluster_mass, parent, monomer_mass)
    np.add.at(cluster_amide_ends, parent, amides_per_monomer)
    # each amide bond has two endpoints and loses one HCl
    masses = (cluster_mass[roots] - M_HCL * cluster_amide_ends[roots] / 2.0)

    n_mol = sizes.size
    if n_mol == 0:
        return sizes, masses, np.ones(0), 0.0, 0.0, 0.0
    Mn = float(masses.mean())
    Mw = float((masses ** 2).sum() / masses.sum()) if masses.sum() > 0 else 0.0
    dispersity = Mw / Mn if Mn > 0 else 0.0
    weights = np.ones(n_mol)
    return sizes, masses, weights, Mn, Mw, dispersity


def summary(s: SystemState) -> dict:
    """A compact scalar snapshot of the system at the current time."""
    _, _, _, Mn, Mw, disp = molecular_weight_distribution(s)
    return {
        "amine_conversion": amine_conversion(s),
        "acyl_conversion": acyl_conversion(s),
        "amide_fraction": acyl_amide_fraction(s),
        "hydrolysis_fraction": hydrolysis_fraction(s),
        "crosslink_density": crosslink_density(s),
        "mean_amides_per_tmc": mean_amides_per_tmc(s),
        "film_thickness_nm": film_thickness_nm(s),
        "largest_cluster_fraction": largest_cluster_fraction(s),
        "Mn": Mn,
        "Mw": Mw,
        "dispersity": disp,
        "n_amide": s.n_amide,
        "n_hydrolyzed": s.n_hydrolyzed,
    }

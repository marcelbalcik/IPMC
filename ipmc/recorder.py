"""Trajectory recording and the :class:`Result` container."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import observables as obs


# Scalar time-series channels captured at every snapshot.
SCALAR_KEYS = [
    "amine_conversion",
    "acyl_conversion",
    "amide_fraction",
    "hydrolysis_fraction",
    "crosslink_density",
    "mean_amides_per_tmc",
    "film_thickness_nm",
    "largest_cluster_fraction",
    "Mn",
    "Mw",
    "dispersity",
    "n_amide",
    "n_hydrolyzed",
]


@dataclass
class Result:
    """Everything a finished run produces."""

    time: np.ndarray
    series: dict[str, np.ndarray]
    n_events: int
    # final-state spatial profiles
    density_profile: np.ndarray
    crosslink_profile: np.ndarray
    layer_centers_nm: np.ndarray
    interface_nm: float
    # final-state molecular-weight distribution
    mwd_sizes: np.ndarray
    mwd_masses: np.ndarray
    config: dict[str, Any] = field(default_factory=dict)

    def final(self) -> dict[str, float]:
        return {k: float(v[-1]) for k, v in self.series.items()}

    def save_npz(self, path: str) -> None:
        np.savez_compressed(
            path,
            time=self.time,
            n_events=self.n_events,
            density_profile=self.density_profile,
            crosslink_profile=self.crosslink_profile,
            layer_centers_nm=self.layer_centers_nm,
            interface_nm=self.interface_nm,
            mwd_sizes=self.mwd_sizes,
            mwd_masses=self.mwd_masses,
            **{f"series__{k}": v for k, v in self.series.items()},
        )

    def save_timeseries_csv(self, path: str) -> None:
        keys = list(self.series.keys())
        header = "time_s," + ",".join(keys)
        cols = [self.time] + [self.series[k] for k in keys]
        data = np.column_stack(cols)
        np.savetxt(path, data, delimiter=",", header=header, comments="")


class Recorder:
    def __init__(self, sim) -> None:
        self.sim = sim
        self._t: list[float] = []
        self._series: dict[str, list[float]] = {k: [] for k in SCALAR_KEYS}

    def snapshot(self) -> None:
        s = self.sim.state
        summ = obs.summary(s)
        self._t.append(self.sim.t)
        for k in SCALAR_KEYS:
            self._series[k].append(summ[k])

    def finalize(self) -> Result:
        s = self.sim.state
        sizes, masses, _w, _Mn, _Mw, _d = obs.molecular_weight_distribution(s)
        centers = (np.arange(s.n_layers) + 0.5) * s.dx
        return Result(
            time=np.asarray(self._t, dtype=float),
            series={k: np.asarray(v, dtype=float) for k, v in self._series.items()},
            n_events=self.sim.n_events,
            density_profile=obs.density_profile(s),
            crosslink_profile=obs.crosslink_profile(s),
            layer_centers_nm=centers,
            interface_nm=s.i_int * s.dx,
            mwd_sizes=sizes,
            mwd_masses=masses,
            config=self.sim.config.to_dict(),
        )

"""The kinetic Monte Carlo driver (Gillespie direct method).

Propensities are held in a ``(6, n_layers)`` matrix ``P`` whose rows are the
reaction categories:

    0 AMID  amidation in layer L
    1 HYD   hydrolysis in layer L
    2 DMU   MPD diffusion  L -> L+1   (toward organic)
    3 DMD   MPD diffusion  L -> L-1   (toward aqueous)
    4 DTU   TMC diffusion  L -> L+1
    5 DTD   TMC diffusion  L -> L-1

Each step draws the waiting time from ``Exp(total propensity)`` and selects a
(category, layer) cell with probability proportional to its propensity, then
executes the corresponding elementary event and refreshes only the cells that
could have changed.
"""

from __future__ import annotations

import math

import numpy as np

from .config import Config
from .recorder import Recorder, Result
from .species import MOLECULES_PER_NM3_PER_MOLAR
from .state import SystemState

# category row indices
AMID, HYD, DMU, DMD, DTU, DTD = range(6)


class Simulation:
    def __init__(self, config: Config, rng=None) -> None:
        self.config = config
        self.rng = rng if rng is not None else np.random.default_rng(config.run.seed)
        self.state = SystemState(config, self.rng)

        s = self.state
        n = s.n_layers

        # stochastic rate constant for the bimolecular amidation reaction:
        #   propensity = k / (N_A * V) * (#amine groups) * (#acyl groups)
        # with V in nm^3 and the molarity conversion folded in.
        self.c_amidation = config.chemistry.k_amidation / (
            MOLECULES_PER_NM3_PER_MOLAR * s.volume_nm3
        )
        self.k_hydrolysis = config.chemistry.k_hydrolysis
        self.hop_mpd = config.transport.d_mpd_nm2_s / (s.dx ** 2)
        self.hop_tmc = config.transport.d_tmc_nm2_s / (s.dx ** 2)
        self.K_mpd = config.transport.partition_mpd

        # per-layer water fraction (drives hydrolysis); full in the aqueous
        # phase, a small residual in the organic phase.
        self.water = np.where(
            np.arange(n) < s.i_int, 1.0, config.transport.water_fraction_organic
        )

        self.P = np.zeros((6, n), dtype=np.float64)
        self.t = 0.0
        self.n_events = 0
        for L in range(n):
            self._refresh(L)

    # ------------------------------------------------------------------ #
    # partition factors at the interface
    # ------------------------------------------------------------------ #
    def _part_mpd(self, src: int, dest: int) -> float:
        i = self.state.i_int
        if src == i - 1 and dest == i:  # aqueous -> organic
            return self.K_mpd
        return 1.0  # organic->aqueous and all within-phase hops

    def _part_tmc(self, src: int, dest: int) -> float:
        i = self.state.i_int
        if (src == i - 1 and dest == i) or (src == i and dest == i - 1):
            return 0.0  # acyl monomer is confined to the organic phase
        return 1.0

    # ------------------------------------------------------------------ #
    def _refresh(self, L: int) -> None:
        """Recompute all six propensity cells for layer L."""
        s = self.state
        n = s.n_layers
        P = self.P

        P[AMID, L] = self.c_amidation * s.amine_eff(L) * s.acyl_eff(L)
        P[HYD, L] = self.k_hydrolysis * self.water[L] * s.acyl_eff_hyd(L)

        n_mpd = s.n_mobile_mpd(L)
        n_tmc = s.n_mobile_tmc(L)

        if L < n - 1:
            thr = s.throttle(L + 1)
            P[DMU, L] = self.hop_mpd * n_mpd * thr * self._part_mpd(L, L + 1)
            P[DTU, L] = self.hop_tmc * n_tmc * thr * self._part_tmc(L, L + 1)
        else:
            P[DMU, L] = 0.0
            P[DTU, L] = 0.0

        if L > 0:
            thr = s.throttle(L - 1)
            P[DMD, L] = self.hop_mpd * n_mpd * thr * self._part_mpd(L, L - 1)
            P[DTD, L] = self.hop_tmc * n_tmc * thr * self._part_tmc(L, L - 1)
        else:
            P[DMD, L] = 0.0
            P[DTD, L] = 0.0

    def _refresh_many(self, layers) -> None:
        n = self.state.n_layers
        for L in layers:
            if 0 <= L < n:
                self._refresh(L)

    # ------------------------------------------------------------------ #
    def step(self) -> bool:
        """Execute one kMC event. Returns False if the system is quiescent."""
        P = self.P
        cat_sums = P.sum(axis=1)
        total = float(cat_sums.sum())
        if total <= 0.0:
            return False

        rng = self.rng
        # advance time first (waiting time ~ Exp(total))
        self.t += -math.log(rng.random()) / total
        self.n_events += 1

        # choose category, then layer within the category
        r = rng.random() * total
        cat = 0
        acc = 0.0
        for k in range(6):
            acc += cat_sums[k]
            if r < acc:
                cat = k
                break
        r_in = r - (acc - cat_sums[cat])
        row = P[cat]
        L = int(np.searchsorted(np.cumsum(row), r_in, side="right"))
        if L >= row.shape[0]:
            L = row.shape[0] - 1

        s = self.state
        if cat == AMID:
            s.do_amidation(L)
            self._refresh_many((L - 1, L, L + 1))  # bonding changes throttle(L)
        elif cat == HYD:
            s.do_hydrolysis(L)
            self._refresh(L)
        elif cat == DMU:
            s.do_diffuse_mpd(L, L + 1)
            self._refresh_many((L, L + 1))
        elif cat == DMD:
            s.do_diffuse_mpd(L, L - 1)
            self._refresh_many((L, L - 1))
        elif cat == DTU:
            s.do_diffuse_tmc(L, L + 1)
            self._refresh_many((L, L + 1))
        else:  # DTD
            s.do_diffuse_tmc(L, L - 1)
            self._refresh_many((L, L - 1))
        return True

    # ------------------------------------------------------------------ #
    def run(self, progress: bool = False) -> Result:
        cfg = self.config.run
        recorder = Recorder(self)
        sample_times = _record_schedule(cfg.t_end_s, cfg.n_record, cfg.log_time)
        si = 0
        recorder.snapshot()  # t = 0

        while self.t < cfg.t_end_s and self.n_events < cfg.max_events:
            alive = self.step()
            # emit any scheduled samples we have passed
            while si < len(sample_times) and self.t >= sample_times[si]:
                recorder.snapshot()
                si += 1
            if not alive:
                break
            if progress and self.n_events % 200_000 == 0:
                print(f"  t={self.t:.4g}s  events={self.n_events:,}  "
                      f"amide={self.state.n_amide:,}")

        recorder.snapshot()  # final state
        return recorder.finalize()


def _record_schedule(t_end: float, n: int, log: bool) -> np.ndarray:
    if n <= 1:
        return np.array([t_end])
    if log:
        # logarithmic spacing captures the fast early kinetics of IP.
        return np.geomspace(max(t_end * 1e-4, 1e-12), t_end, n)
    return np.linspace(t_end / n, t_end, n)


def run_simulation(config: Config, rng=None, progress: bool = False) -> Result:
    """Convenience wrapper: build a :class:`Simulation` and run it to completion."""
    return Simulation(config, rng=rng).run(progress=progress)

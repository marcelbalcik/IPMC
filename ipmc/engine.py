"""The kinetic Monte Carlo driver (Gillespie direct method).

All propensities are built from the :class:`~ipmc.scheme.ReactionScheme`'s
explicit rate coefficients -- nothing here is hard-coded chemistry. Propensities
are held in a ``(6, n_layers)`` matrix ``P`` whose rows are the categories:

    0 AMID  amidation in layer L
    1 HYD   hydrolysis in layer L
    2 DMU   MPD diffusion  L -> L+1   (toward organic)
    3 DMD   MPD diffusion  L -> L-1   (toward aqueous)
    4 DTU   TMC diffusion  L -> L+1
    5 DTD   TMC diffusion  L -> L-1

Amidation in a layer is ``c_vol * sum_{sa,sc} K[sa,sc] * amine_groups[sa] *
acyl_groups[sc]`` with ``c_vol = 1/(N_A V)`` and ``K`` the per-state amidation
coefficients (the unequal-reactivity table). Diffusion is a hop of rate
``D/dx^2`` scaled by interface partitioning and a crowding (free-volume) term
that makes film growth self-limiting -- the rate-coefficient analogue of
mcPolymer's conversion-dependent kt.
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
        scheme = config.scheme
        T = scheme.temperature_K

        # --- kinetics, sourced entirely from the scheme ------------------- #
        # amidation coefficient table K[sa, sc] (L mol^-1 s^-1)
        self.K_am = np.zeros((2, 3), dtype=np.float64)
        for ch in scheme.amidation:
            kval = ch.k.at(T)
            if ch.amine_state is None:
                self.K_am[:, ch.acyl_state] = kval
            else:
                self.K_am[ch.amine_state, ch.acyl_state] = kval
        # macro -> micro volume factor for the bimolecular reaction
        self.c_vol = 1.0 / (MOLECULES_PER_NM3_PER_MOLAR * s.volume_nm3)

        self.k_hyd = np.zeros(3, dtype=np.float64)
        for ch in scheme.hydrolysis:
            self.k_hyd[ch.acyl_state] = ch.k.at(T)

        hop_mpd = scheme.hop("MPD")
        hop_tmc = scheme.hop("TMC")
        self.hop_mpd_rate = (hop_mpd.k.at(T) / s.dx ** 2) if hop_mpd else 0.0
        self.hop_tmc_rate = (hop_tmc.k.at(T) / s.dx ** 2) if hop_tmc else 0.0
        self.hop_mpd = hop_mpd
        self.hop_tmc = hop_tmc

        # per-layer water fraction (drives hydrolysis)
        self.water = np.where(
            np.arange(n) < s.i_int, 1.0, config.water_fraction_organic
        )

        self.P = np.zeros((6, n), dtype=np.float64)
        self.t = 0.0
        self.n_events = 0
        for L in range(n):
            self._refresh(L)

    # ------------------------------------------------------------------ #
    def _crowding(self, hop, dest: int) -> float:
        """Free-volume / occupancy throttle for hopping into ``dest``."""
        if hop is None or hop.crowding == "none":
            return 1.0
        phi = self.state.bonded_count[dest] / self.state.phi_ref
        if hop.crowding == "free_volume":
            return max(0.0, 1.0 - phi)
        # "exp"
        return math.exp(-hop.crowding_beta * phi)

    def _partition(self, hop, src: int, dest: int) -> float:
        """Interface-crossing factor. partition==0 confines the species."""
        i = self.state.i_int
        up = src == i - 1 and dest == i      # aqueous -> organic
        dn = src == i and dest == i - 1      # organic -> aqueous
        if up or dn:
            if hop.partition == 0.0:
                return 0.0
            return hop.partition if up else 1.0
        return 1.0

    # ------------------------------------------------------------------ #
    def _amidation_weights(self, L: int) -> np.ndarray:
        """W[sa, sc] = K[sa,sc] * amine_groups[sa] * acyl_groups[sc]."""
        ag = np.array(self.state.amine_groups(L), dtype=np.float64)  # (2,)
        cg = np.array(self.state.acyl_groups(L), dtype=np.float64)   # (3,)
        return self.K_am * np.outer(ag, cg)

    def _refresh(self, L: int) -> None:
        s = self.state
        n = s.n_layers
        P = self.P

        P[AMID, L] = self.c_vol * self._amidation_weights(L).sum()

        cg = self.state.acyl_groups(L)
        P[HYD, L] = self.water[L] * (
            self.k_hyd[0] * cg[0] + self.k_hyd[1] * cg[1] + self.k_hyd[2] * cg[2]
        )

        n_mpd = s.n_mobile_mpd(L)
        n_tmc = s.n_mobile_tmc(L)

        if L < n - 1:
            P[DMU, L] = (self.hop_mpd_rate * n_mpd
                         * self._crowding(self.hop_mpd, L + 1)
                         * self._partition(self.hop_mpd, L, L + 1))
            P[DTU, L] = (self.hop_tmc_rate * n_tmc
                         * self._crowding(self.hop_tmc, L + 1)
                         * self._partition(self.hop_tmc, L, L + 1))
        else:
            P[DMU, L] = 0.0
            P[DTU, L] = 0.0

        if L > 0:
            P[DMD, L] = (self.hop_mpd_rate * n_mpd
                         * self._crowding(self.hop_mpd, L - 1)
                         * self._partition(self.hop_mpd, L, L - 1))
            P[DTD, L] = (self.hop_tmc_rate * n_tmc
                         * self._crowding(self.hop_tmc, L - 1)
                         * self._partition(self.hop_tmc, L, L - 1))
        else:
            P[DMD, L] = 0.0
            P[DTD, L] = 0.0

    def _refresh_many(self, layers) -> None:
        n = self.state.n_layers
        for L in layers:
            if 0 <= L < n:
                self._refresh(L)

    # ------------------------------------------------------------------ #
    def _sample_index(self, weights: np.ndarray):
        """Return a flat index into ``weights`` with prob proportional to it."""
        flat = weights.ravel()
        total = flat.sum()
        r = self.rng.random() * total
        idx = int(np.searchsorted(np.cumsum(flat), r, side="right"))
        if idx >= flat.size:
            idx = flat.size - 1
        return idx

    def step(self) -> bool:
        """Execute one kMC event. Returns False if the system is quiescent."""
        P = self.P
        cat_sums = P.sum(axis=1)
        total = float(cat_sums.sum())
        if total <= 0.0:
            return False

        rng = self.rng
        self.t += -math.log(rng.random()) / total
        self.n_events += 1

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
            w = self._amidation_weights(L)
            flat = self._sample_index(w)
            sa, sc = divmod(flat, 3)
            s.bond(L, sa, sc)
            self._refresh_many((L - 1, L, L + 1))  # bonding changes crowding(L)
        elif cat == HYD:
            cg = np.array(s.acyl_groups(L), dtype=np.float64)
            sc = self._sample_index(self.k_hyd * cg)
            s.hydrolyze(L, sc)
            self._refresh(L)
        elif cat == DMU:
            s.diffuse_mpd(L, L + 1)
            self._refresh_many((L, L + 1))
        elif cat == DMD:
            s.diffuse_mpd(L, L - 1)
            self._refresh_many((L, L - 1))
        elif cat == DTU:
            s.diffuse_tmc(L, L + 1)
            self._refresh_many((L, L + 1))
        else:  # DTD
            s.diffuse_tmc(L, L - 1)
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
        return np.geomspace(max(t_end * 1e-4, 1e-12), t_end, n)
    return np.linspace(t_end / n, t_end, n)


def run_simulation(config: Config, rng=None, progress: bool = False) -> Result:
    """Convenience wrapper: build a :class:`Simulation` and run it to completion."""
    return Simulation(config, rng=rng).run(progress=progress)

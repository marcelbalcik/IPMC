"""Diffusion + interface partitioning reproduces the expected equilibrium.

With only the amine monomer present and no reaction, MPD hops between an aqueous
layer and an organic layer. The aqueous->organic hop is scaled by the partition
coefficient K, the reverse by 1, so detailed balance gives a stationary mean
organic occupancy of N * K / (1 + K).
"""

import numpy as np

from ipmc.config import (
    Config, GeometryConfig, ChemistryConfig, TransportConfig, InitialConfig, RunConfig,
)
from ipmc.engine import Simulation
from ipmc.species import MPD


def _partition_sim(K, seed):
    geom = GeometryConfig(n_layers=2, n_aqueous_layers=1,
                          layer_thickness_nm=2.0, area_nm2=1000.0)
    chem = ChemistryConfig(k_amidation=0.0, k_hydrolysis=0.0)
    trans = TransportConfig(d_mpd_nm2_s=400.0, d_tmc_nm2_s=0.0, partition_mpd=K)
    run = RunConfig(t_end_s=1e9, max_events=1, seed=seed, n_record=2)
    cfg = Config(geometry=geom, chemistry=chem, transport=trans,
                 initial=InitialConfig(c_mpd_aqueous_M=0.5, c_tmc_organic_M=0.0),
                 run=run)
    return Simulation(cfg)


def test_partition_equilibrium():
    K = 0.6
    sim = _partition_sim(K, seed=0)
    N = sim.state.N_mpd
    assert N > 100  # enough particles for a meaningful average

    # burn-in, then time-average the organic-layer occupancy
    for _ in range(20_000):
        sim.step()

    total_w = 0.0
    weighted_n_org = 0.0
    t_prev = sim.t
    n_org_prev = int(sim.state.n_mobile_mpd(1))
    for _ in range(80_000):
        sim.step()
        dt = sim.t - t_prev
        weighted_n_org += n_org_prev * dt
        total_w += dt
        t_prev = sim.t
        n_org_prev = int(sim.state.n_mobile_mpd(1))

    mean_org = weighted_n_org / total_w
    expected = N * K / (1.0 + K)
    assert abs(mean_org - expected) / expected < 0.05, (mean_org, expected)


def test_mpd_conserved_during_diffusion():
    sim = _partition_sim(0.8, seed=1)
    N = sim.state.N_mpd
    for _ in range(5000):
        sim.step()
        n0 = sim.state.n_mobile_mpd(0)
        n1 = sim.state.n_mobile_mpd(1)
        assert n0 + n1 == N  # no reaction => all MPD stay mobile and counted

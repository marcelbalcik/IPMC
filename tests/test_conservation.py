"""Conservation laws and structural invariants over a full run."""

import numpy as np

from ipmc.config import Config, GeometryConfig, RunConfig
from ipmc.engine import Simulation
from ipmc.species import MPD, TMC, F_AMINE, F_ACYL


def _short_config(seed=0):
    # A deliberately small, fast system so the suite runs quickly and
    # independently of the (richer) library defaults.
    cfg = Config()
    cfg.geometry = GeometryConfig(n_layers=20, n_aqueous_layers=3,
                                  layer_thickness_nm=2.0, area_nm2=300.0)
    cfg.run = RunConfig(t_end_s=0.5, max_events=200_000, seed=seed, n_record=20)
    return cfg


def test_invariants_hold_after_run():
    sim = Simulation(_short_config())
    sim.run()
    s = sim.state
    s.validate_invariants()


def test_monomer_and_group_conservation():
    sim = Simulation(_short_config(seed=3))
    sim.run()
    s = sim.state

    # monomer counts are conserved
    assert int(np.count_nonzero(s.mtype == MPD)) == s.N_mpd
    assert int(np.count_nonzero(s.mtype == TMC)) == s.N_tmc

    # reacted groups never exceed functionality
    assert s.n_reacted[s.mtype == MPD].max(initial=0) <= F_AMINE
    assert s.n_reacted[s.mtype == TMC].max(initial=0) <= F_ACYL

    # amides on MPD == amides on TMC == global amide count
    amide_mpd = int(s.n_reacted[s.mtype == MPD].sum())
    amide_tmc = int((s.n_reacted - s.n_hyd)[s.mtype == TMC].sum())
    assert amide_mpd == amide_tmc == s.n_amide

    # cluster sizes partition all monomers
    assert int(s.ds.component_sizes().sum()) == s.N


def test_bonded_count_matches_layers():
    sim = Simulation(_short_config(seed=7))
    sim.run()
    s = sim.state
    recomputed = np.zeros(s.n_layers, dtype=np.int64)
    bonded_idx = np.where(s.bonded)[0]
    if bonded_idx.size:
        np.add.at(recomputed, s.layer[bonded_idx], 1)
    assert np.array_equal(recomputed, s.bonded_count)


def test_conversion_monotonic_and_bounded():
    sim = Simulation(_short_config(seed=11))
    res = sim.run()
    conv = res.series["amine_conversion"]
    assert np.all(conv >= -1e-12) and np.all(conv <= 1.0 + 1e-9)
    # conversion is non-decreasing in time
    assert np.all(np.diff(conv) >= -1e-9)

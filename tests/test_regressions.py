"""Regression tests for specific bugs."""

import numpy as np

from ipmc.config import (
    Config, GeometryConfig, ChemistryConfig, TransportConfig, InitialConfig, RunConfig,
)
from ipmc.engine import Simulation


def test_fully_hydrolyzed_tmc_can_diffuse():
    """A TMC hydrolysed on all three groups is unbonded (mobile) with
    n_reacted == 3, which is not a valid tmc_by_class index. Diffusing it must
    not raise. Reproduced by cranking hydrolysis and TMC mobility."""
    geom = GeometryConfig(n_layers=8, n_aqueous_layers=2,
                          layer_thickness_nm=2.0, area_nm2=1000.0)
    chem = ChemistryConfig(k_amidation=10.0, k_hydrolysis=200.0)
    trans = TransportConfig(d_mpd_nm2_s=50.0, d_tmc_nm2_s=200.0,
                            water_fraction_organic=1.0)
    run = RunConfig(t_end_s=2.0, max_events=500_000, seed=4, n_record=5)
    cfg = Config(geometry=geom, chemistry=chem, transport=trans,
                 initial=InitialConfig(c_mpd_aqueous_M=0.3, c_tmc_organic_M=0.3),
                 run=run)
    sim = Simulation(cfg)
    sim.run()  # must not raise
    sim.state.validate_invariants()
    # confirm the corner case actually occurred
    is_tmc = sim.state.mtype == 1
    assert int((sim.state.n_hyd[is_tmc] == 3).sum()) > 0

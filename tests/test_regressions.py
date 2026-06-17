"""Regression tests for specific bugs."""

import numpy as np

from ipmc.config import Config, GeometryConfig, InitialConfig, RunConfig
from ipmc.scheme import Amidation, Hop, Hydrolysis, RateCoefficient, ReactionScheme
from ipmc.engine import Simulation


def test_fully_hydrolyzed_tmc_can_diffuse():
    """A TMC hydrolysed on all three groups is unbonded (mobile) with
    n_reacted == 3, which is not a valid tmc_by_class index. Diffusing it must
    not raise. Reproduced by cranking hydrolysis and TMC mobility."""
    geom = GeometryConfig(n_layers=8, n_aqueous_layers=2,
                          layer_thickness_nm=2.0, area_nm2=1000.0)
    scheme = ReactionScheme(
        amidation=[Amidation(acyl_state=s, k=RateCoefficient(value=10.0)) for s in (0, 1, 2)],
        hydrolysis=[Hydrolysis(acyl_state=s, k=RateCoefficient(value=200.0)) for s in (0, 1, 2)],
        hops=[Hop(species="MPD", k=RateCoefficient(value=50.0), partition=0.6),
              Hop(species="TMC", k=RateCoefficient(value=200.0), partition=0.0)],
    )
    run = RunConfig(t_end_s=2.0, max_events=500_000, seed=4, n_record=5)
    cfg = Config(geometry=geom, scheme=scheme,
                 initial=InitialConfig(c_mpd_aqueous_M=0.3, c_tmc_organic_M=0.3),
                 run=run, water_fraction_organic=1.0)
    sim = Simulation(cfg)
    sim.run()  # must not raise
    sim.state.validate_invariants()
    is_tmc = sim.state.mtype == 1
    assert int((sim.state.n_hyd[is_tmc] == 3).sum()) > 0

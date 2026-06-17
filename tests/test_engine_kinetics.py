"""Validate the Gillespie core against analytic second-order kinetics.

In a single well-mixed layer with no diffusion, no hydrolysis and substitution
factors switched off, the amine + acyl -> amide reaction has propensity
``c * A * B`` where A, B are free-group counts. Starting with equal group
counts A0 == B0, the count obeys dA/dt = -c A^2, i.e.

    A(t) = A0 / (1 + A0 c t).

We check the ensemble-mean stochastic trajectory matches this.
"""

import numpy as np

from ipmc.config import Config, GeometryConfig, InitialConfig, RunConfig
from ipmc.scheme import Amidation, Hop, Hydrolysis, RateCoefficient, ReactionScheme
from ipmc.engine import Simulation
from ipmc.species import MOLECULES_PER_NM3_PER_MOLAR, F_AMINE, F_ACYL


def _no_substitution_scheme(k_am):
    """Equal reactivity for all states, no hydrolysis, no diffusion -> the
    group-count kinetics are clean second order."""
    return ReactionScheme(
        amidation=[Amidation(acyl_state=s, k=RateCoefficient(value=k_am)) for s in (0, 1, 2)],
        hydrolysis=[Hydrolysis(acyl_state=s, k=RateCoefficient(value=0.0)) for s in (0, 1, 2)],
        hops=[Hop(species="MPD", k=RateCoefficient(value=0.0)),
              Hop(species="TMC", k=RateCoefficient(value=0.0))],
    )


def _well_mixed_config(seed):
    # One layer that is "aqueous" plus a thin organic layer required by the
    # geometry (n_aqueous_layers < n_layers). We disable diffusion so the
    # organic layer never participates, and load MPD and TMC so that total
    # amine groups == total acyl groups.
    #
    # MPD count m, TMC count t: amine groups = 2m, acyl groups = 3t.
    # Choose m=300, t=200 -> 600 == 600.
    geom = GeometryConfig(n_layers=2, n_aqueous_layers=1,
                          layer_thickness_nm=2.0, area_nm2=1000.0)
    conv = MOLECULES_PER_NM3_PER_MOLAR * geom.layer_volume_nm3
    c_mpd = 300 / conv
    # We place BOTH MPD and TMC in the single aqueous layer via the helper
    # below; diffusion is disabled so geometry is irrelevant.
    run = RunConfig(t_end_s=0.05, max_events=10_000, seed=seed, n_record=2)
    return Config(geometry=geom, scheme=_no_substitution_scheme(80.0),
                  initial=InitialConfig(c_mpd_aqueous_M=c_mpd, c_tmc_organic_M=0.0),
                  run=run)


def _put_both_in_layer0(sim, n_tmc):
    """Helper: relocate TMC creation into layer 0 by rebuilding the state.

    Simpler approach used here: directly add TMC monomers to layer 0 of an
    already-built MPD-only state.
    """
    s = sim.state
    # Append TMC monomers to layer 0.
    import numpy as np
    from ipmc.species import TMC
    base = s.N
    s.N += n_tmc
    s.mtype = np.concatenate([s.mtype, np.full(n_tmc, TMC, dtype=np.int8)])
    s.layer = np.concatenate([s.layer, np.zeros(n_tmc, dtype=np.int32)])
    s.n_reacted = np.concatenate([s.n_reacted, np.zeros(n_tmc, dtype=np.int8)])
    s.n_hyd = np.concatenate([s.n_hyd, np.zeros(n_tmc, dtype=np.int8)])
    s.bonded = np.concatenate([s.bonded, np.zeros(n_tmc, dtype=bool)])
    from ipmc.unionfind import DisjointSet
    s.ds = DisjointSet(s.N)
    s.N_tmc = n_tmc
    for k in range(base, s.N):
        s.tmc_by_class[0][0].add(k)
        s.mobile_tmc[0].add(k)
    counts = np.bincount(s.layer, minlength=s.n_layers)
    s.phi_ref = float(max(1, counts.max()))
    # refresh propensities
    for L in range(s.n_layers):
        sim._refresh(L)


def test_second_order_kinetics_matches_analytic():
    n_tmc = 200
    A0 = 600.0  # 2*300 amine == 3*200 acyl
    t_check = np.array([0.005, 0.01, 0.02, 0.04])

    n_runs = 40
    traj = np.zeros((n_runs, len(t_check)))
    c_am = None
    for r in range(n_runs):
        sim = Simulation(_well_mixed_config(seed=r))
        _put_both_in_layer0(sim, n_tmc)
        # equal-reactivity scheme -> effective per-pair coefficient = c_vol * k
        c_am = sim.c_vol * sim.K_am[0, 0]
        # step through, sampling free amine count at the check times
        ci = 0
        # record at t=0 handled implicitly (A0). Walk events.
        while ci < len(t_check):
            t_prev = sim.t
            alive = sim.step()
            # the count is piecewise-constant; the value over [t_prev, sim.t)
            # is the count BEFORE this event executed... but we sampled after.
            while ci < len(t_check) and sim.t >= t_check[ci]:
                free_amine = 2 * sim.state.N_mpd - sim.state.n_amide
                traj[r, ci] = free_amine
                ci += 1
            if not alive:
                # fill remaining with current value
                while ci < len(t_check):
                    traj[r, ci] = 2 * sim.state.N_mpd - sim.state.n_amide
                    ci += 1
                break

    mean = traj.mean(axis=0)
    analytic = A0 / (1.0 + A0 * c_am * t_check)
    rel_err = np.abs(mean - analytic) / analytic
    assert np.all(rel_err < 0.06), (mean, analytic, rel_err)


def test_determinism_same_seed():
    from ipmc.config import Config, GeometryConfig, RunConfig

    def _cfg():
        c = Config()
        c.geometry = GeometryConfig(n_layers=20, n_aqueous_layers=3,
                                    layer_thickness_nm=2.0, area_nm2=300.0)
        c.run = RunConfig(t_end_s=0.5, max_events=200_000, seed=123, n_record=15)
        return c

    r1 = Simulation(_cfg()).run()
    r2 = Simulation(_cfg()).run()
    assert r1.n_events == r2.n_events
    assert np.allclose(r1.series["amine_conversion"], r2.series["amine_conversion"])
    assert np.array_equal(r1.density_profile, r2.density_profile)

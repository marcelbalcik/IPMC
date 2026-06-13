"""Observable math on a hand-built, known topology."""

import numpy as np

from ipmc import observables as obs
from ipmc.config import Config, GeometryConfig
from ipmc.engine import Simulation
from ipmc.species import MPD, TMC, M_MPD, M_TMC, M_HCL
from ipmc.unionfind import DisjointSet


def _tiny_state():
    # A small system; we then overwrite its arrays to a known topology.
    cfg = Config()
    cfg.geometry = GeometryConfig(n_layers=3, n_aqueous_layers=1,
                                  layer_thickness_nm=1.0, area_nm2=10.0)
    sim = Simulation(cfg)
    s = sim.state

    # 5 monomers: 0,1,4 = MPD ; 2,3 = TMC
    s.N = 5
    s.N_mpd = 3
    s.N_tmc = 2
    s.mtype = np.array([MPD, MPD, TMC, TMC, MPD], dtype=np.int8)
    s.layer = np.array([0, 0, 0, 1, 0], dtype=np.int32)
    # amides: TMC2 bonded to MPD0, MPD1, MPD4 (3 amides => full crosslink)
    #         TMC3 isolated but hydrolysed once
    s.n_reacted = np.array([1, 1, 3, 1, 1], dtype=np.int8)
    s.n_hyd = np.array([0, 0, 0, 1, 0], dtype=np.int8)
    s.bonded = np.array([True, True, True, False, True])
    s.n_amide = 3
    s.n_hydrolyzed = 1
    s.ds = DisjointSet(5)
    s.ds.union(0, 2)
    s.ds.union(1, 2)
    s.ds.union(4, 2)  # cluster {0,1,2,4}; {3} alone
    s.bonded_count = np.array([4, 0, 0], dtype=np.int64)
    s.phi_ref = 4.0
    return s


def test_crosslink_density_and_amides():
    s = _tiny_state()
    assert obs.crosslink_density(s) == 0.5  # 1 of 2 TMC is a full crosslink
    assert obs.mean_amides_per_tmc(s) == 1.5  # (3 + 0) / 2


def test_conversions():
    s = _tiny_state()
    # amine groups = 2*3 = 6; amides on amine = 3
    assert abs(obs.amine_conversion(s) - 3 / 6) < 1e-12
    # acyl groups = 3*2 = 6; consumed = 3 amide + 1 hyd = 4
    assert abs(obs.acyl_conversion(s) - 4 / 6) < 1e-12
    assert abs(obs.acyl_amide_fraction(s) - 3 / 6) < 1e-12
    assert abs(obs.hydrolysis_fraction(s) - 1 / 6) < 1e-12


def test_mwd_sizes_and_masses():
    s = _tiny_state()
    sizes, masses, _w, Mn, Mw, disp = obs.molecular_weight_distribution(s)
    assert sorted(sizes.tolist()) == [1, 4]

    # big cluster: 3 MPD + 1 TMC, 3 amide bonds -> lose 3 HCl
    big = 3 * M_MPD + 1 * M_TMC - 3 * M_HCL
    small = M_TMC  # isolated TMC, no amide bonds (hydrolysis loses no mass here)
    assert np.isclose(sorted(masses.tolist())[0], small)
    assert np.isclose(sorted(masses.tolist())[1], big)

    Mn_expected = (big + small) / 2
    Mw_expected = (big ** 2 + small ** 2) / (big + small)
    assert np.isclose(Mn, Mn_expected)
    assert np.isclose(Mw, Mw_expected)
    assert np.isclose(disp, Mw_expected / Mn_expected)


def test_profiles_and_largest_cluster():
    s = _tiny_state()
    assert obs.largest_cluster_fraction(s) == 4 / 5
    np.testing.assert_array_equal(obs.density_profile(s), [4, 0, 0])
    # full crosslinks per layer: TMC2 (3 amides) is in layer 0
    np.testing.assert_array_equal(obs.crosslink_profile(s), [1, 0, 0])

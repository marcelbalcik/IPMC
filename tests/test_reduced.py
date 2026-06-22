"""The reduced (identifiable) parameterization."""

import numpy as np

from ipmc import reduced_scheme, default_scheme


def test_reduced_scheme_geometric_substitution():
    sch = reduced_scheme(k_amidation=1000.0, substitution=0.5, k_hydrolysis=2.0)
    assert sch.k_amidation() == [1000.0, 500.0, 250.0]
    assert sch.k_hydrolysis() == [2.0, 1.0, 0.5]


def test_reduced_scheme_transport_fixed():
    sch = reduced_scheme(d_mpd=200.0, partition_mpd=0.3, beta=1.0)
    assert sch.diffusivity("MPD") == 200.0
    assert sch.hop("MPD").partition == 0.3
    assert sch.hop("MPD").crowding_beta == 1.0
    assert sch.hop("TMC").partition == 0.0  # TMC always confined


def test_reduced_scheme_validates():
    reduced_scheme().validate()  # must not raise


def test_substitution_one_is_equal_reactivity():
    sch = reduced_scheme(k_amidation=500.0, substitution=1.0)
    assert sch.k_amidation() == [500.0, 500.0, 500.0]

"""Reaction-scheme construction, model-file parsing, and Arrhenius handling."""

import math

import numpy as np
import pytest

from ipmc.config import Config, default_scheme
from ipmc.engine import Simulation
from ipmc.modelfile import parse_model, to_model_text
from ipmc.scheme import RateCoefficient, ReactionScheme


MODEL = """
# a small MPD-TMC scheme
temperature K=300
species MPD 108.14 amine=2
species TMC 265.48 acyl=3
solvent H2O

amine + acyl{0} --k= 100  --> amide   // first acyl
amine + acyl{1} --k= 50   --> amide
amine + acyl{2} --k= 20   --> amide

acyl{0} + H2O --k= 0.4 --> COOH
acyl{1} + H2O --k= 0.2 --> COOH
acyl{2} + H2O --k= 0.1 --> COOH

hop MPD D=120 partition=0.5 crowding=free_volume
hop TMC D=10  partition=0.0 crowding=none
"""


def test_parse_model_basic():
    sch = parse_model(MODEL)
    assert sch.temperature_K == 300.0
    assert sch.k_amidation() == [100.0, 50.0, 20.0]
    assert sch.k_hydrolysis() == [0.4, 0.2, 0.1]
    assert sch.diffusivity("MPD") == 120.0
    assert sch.diffusivity("TMC") == 10.0
    hop = sch.hop("MPD")
    assert hop.partition == 0.5 and hop.crowding == "free_volume"
    assert sch.hop("TMC").partition == 0.0


def test_arrhenius_coefficient():
    rc = RateCoefficient(A=1.0e9, Ea=30_000.0)
    expected = 1.0e9 * math.exp(-30_000.0 / (8.314462618 * 298.15))
    assert math.isclose(rc.at(298.15), expected, rel_tol=1e-12)
    # plain value ignores temperature
    assert RateCoefficient(value=7.0).at(500.0) == 7.0


def test_arrhenius_in_model_file():
    sch = parse_model(
        "amine + acyl{0} --k= A=4.31e9 Ea=35000 --> amide\n"
        "amine + acyl{1} --k= 5 --> amide\n"
        "amine + acyl{2} --k= 2 --> amide\n"
        "acyl{0} + H2O --k= 0 --> COOH\n"
        "acyl{1} + H2O --k= 0 --> COOH\n"
        "acyl{2} + H2O --k= 0 --> COOH\n"
        "hop MPD D=1 partition=1\nhop TMC D=0 partition=0\n"
    )
    k0 = 4.31e9 * math.exp(-35000.0 / (8.314462618 * 298.15))
    assert math.isclose(sch.k_amidation()[0], k0, rel_tol=1e-12)


def test_roundtrip_text():
    sch = default_scheme()
    sch2 = parse_model(to_model_text(sch))
    assert sch2.k_amidation() == sch.k_amidation()
    assert sch2.k_hydrolysis() == sch.k_hydrolysis()
    assert sch2.diffusivity("MPD") == sch.diffusivity("MPD")
    assert sch2.hop("TMC").partition == sch.hop("TMC").partition


def test_scheme_validation_requires_all_acyl_states():
    bad = ReactionScheme(
        amidation=[],  # missing 0,1,2
        hydrolysis=[],
        hops=[],
    )
    with pytest.raises(ValueError):
        bad.validate()


def test_config_roundtrip_through_dict():
    cfg = Config()
    cfg2 = Config.from_dict(cfg.to_dict())
    assert cfg2.scheme.k_amidation() == cfg.scheme.k_amidation()
    assert cfg2.geometry.n_layers == cfg.geometry.n_layers
    assert cfg2.water_fraction_organic == cfg.water_fraction_organic


def test_engine_uses_scheme_coefficients():
    # swapping the scheme changes the amidation propensity table the engine builds
    cfg = Config()
    cfg.scheme = parse_model(MODEL)
    sim = Simulation(cfg)
    assert sim.K_am[0, 0] == 100.0
    assert sim.K_am[0, 1] == 50.0
    assert sim.K_am[0, 2] == 20.0
    # amine_state=None fills both amine rows equally
    assert np.array_equal(sim.K_am[0], sim.K_am[1])

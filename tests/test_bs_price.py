import json
from math import exp
from pathlib import Path

import pytest
from scipy.stats import norm

from bs_price import bs_price, compute_d1_d2
from tests.cases import INVALID_INPUTS

REFERENCE_PATH = Path(__file__).parent / "data" / "quantlib_reference.json"
with open(REFERENCE_PATH) as f:
    REFERENCE = json.load(f)["points"]

def test_hull_call():
    price = bs_price(42, 40, 0.5, 0.10, 0.20, "call")
    assert price == pytest.approx(4.759, abs=1e-3)

def test_hull_put():
    price = bs_price(42, 40, 0.5, 0.10, 0.20, "put")
    assert price == pytest.approx(0.809, abs=1e-3)

def test_deep_itm_call_is_intrinsic_value():
    S, K, T, r, sigma = 100, 40, 0.1, 0.10, 0.20
    expected = S - K * exp(-r * T)
    assert bs_price(S, K, T, r, sigma, "call") == pytest.approx(expected, abs=1e-2)

def test_deep_otm_call_is_almost_zero():
    S, K, T, r, sigma = 10, 100, 0.1, 0.10, 0.20
    assert bs_price(S, K, T, r, sigma, "call") == pytest.approx(0, abs=1e-2)

@pytest.mark.parametrize("S, K, T, r, sigma", [
    (80, 67, 0.7, 0.10, 0.30),
    (100, 20, 0.2, 0.10, 0.15),
    (10, 50, 0.5, 0.20, 0.40),
])

def test_put_matches_direct_formula(S, K, T, r, sigma):
    d1, d2 = compute_d1_d2(S, K, T, r, sigma)
    direct = K * exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    assert bs_price(S, K, T, r, sigma, "put") == pytest.approx(direct)

def test_invalid_option_type_raises():
    with pytest.raises(ValueError):
        bs_price(42, 40, 0.5, 0.10, 0.20, "banana")

@pytest.mark.parametrize("S, option_type, expected", [
    (40, "call", 0),
    (40, "put", 0),
    (42, "call", 2),
    (42, "put", 0),
    (35, "call", 0),
    (35, "put", 5),
])
def test_price_at_expiry_is_payoff(S, option_type, expected):
    price = bs_price(S=S, K=40, T=0, r=0.10, sigma=0.20, option_type=option_type)
    assert price == pytest.approx(expected, abs=1e-12)

def test_invalid_option_type_raises_at_expiry():
    with pytest.raises(ValueError):
        bs_price(S=42, K=40, T=0, r=0.10, sigma=0.20, option_type="cal")

@pytest.mark.parametrize("S, sigma, option_type, expected", [
    (38.04917698002856, 0, "call", 0),
    (38.04917698002856, 0, "put", 0),
    (42, 0, "call", 3.9508230199714376),
    (42, 0, "put", 0),
    (35, 0, "call", 0),
    (35, 0, "put", 3.0491769800285624),
    (42, 1e-6, "call", 3.9508230199714376),
    (42, 1e-6, "put", 0),
    (35, 1e-6, "call", 0),
    (35, 1e-6, "put", 3.0491769800285624),
])
def test_price_with_zero_and_near_zero_volatility(S, sigma, option_type, expected):
    price = bs_price(S=S, K=40, T=0.5, r=0.10, sigma=sigma, option_type=option_type)
    assert price == pytest.approx(expected, abs=1e-12)

def test_invalid_option_type_raises_at_zero_volatility():
    with pytest.raises(ValueError):
        bs_price(S=42, K=40, T=0.5, r=0.10, sigma=0, option_type="cal")

@pytest.mark.parametrize("S, option_type, expected", [
    (40, "call", 0),
    (40, "put", 0),
    (42, "call", 2),
    (42, "put", 0),
    (35, "call", 0),
    (35, "put", 5),
])
def test_price_with_zero_volatility_at_expiry_is_payoff(S, option_type, expected):
    price = bs_price(S=S, K=40, T=0, r=0.10, sigma=0, option_type=option_type)
    assert price == pytest.approx(expected, abs=1e-12)

@pytest.mark.parametrize("overrides, bad_arg", INVALID_INPUTS)
def test_invalid_inputs_raises(overrides, bad_arg):
    params = dict(S=42, K=40, T=0.5, r=0.10, sigma=0.20, option_type="call")
    params.update(overrides)
    with pytest.raises(ValueError, match=bad_arg):
        bs_price(**params)

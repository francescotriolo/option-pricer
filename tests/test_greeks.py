import json
from pathlib import Path

import pytest

import random

from bs_price import bs_price
from greeks import delta, gamma, vega, theta
from tests.grid import GRID, MONEYNESS

REFERENCE_PATH = Path(__file__).parent / "data" / "quantlib_reference.json"
with open(REFERENCE_PATH) as f:
    REFERENCE = json.load(f)["points"]

@pytest.mark.parametrize("K, T, r, sigma", GRID)
@pytest.mark.parametrize("moneyness", MONEYNESS)
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_delta_matches_finite_difference(K, T, r, sigma, moneyness, option_type):
    S = K * moneyness
    eps = 1e-4
    price_up = bs_price(S+eps, K, T, r, sigma, option_type)
    price_down = bs_price(S-eps, K, T, r, sigma, option_type)
    numeric = (price_up - price_down) / (2 * eps)
    assert delta(S, K, T, r, sigma, option_type) == pytest.approx(numeric, abs=1e-8)

@pytest.mark.parametrize("K, T, r, sigma", GRID)
@pytest.mark.parametrize("moneyness", MONEYNESS)
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_gamma_matches_finite_difference(K, T, r, sigma, moneyness, option_type):
    S = K * moneyness
    eps = 0.01
    price_up = bs_price(S+eps, K, T, r, sigma, option_type)
    price_down = bs_price(S-eps, K, T, r, sigma, option_type)
    price_mid = bs_price(S, K, T, r, sigma, option_type)
    numeric = (price_up - 2*price_mid + price_down) / (eps**2)
    assert gamma(S, K, T, r, sigma) == pytest.approx(numeric, abs=1e-6)

@pytest.mark.parametrize("K, T, r, sigma", GRID)
@pytest.mark.parametrize("moneyness", MONEYNESS)
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_vega_matches_finite_difference(K, T, r, sigma, moneyness, option_type):
    S = K * moneyness
    eps = 2e-6
    price_up = bs_price(S, K, T, r, sigma+eps, option_type)
    price_down = bs_price(S, K, T, r, sigma-eps, option_type)
    numeric = (price_up - price_down) / (2*eps)
    assert vega(S, K, T, r, sigma) == pytest.approx(numeric, rel=1e-6)

@pytest.mark.parametrize("K, T, r, sigma", GRID)
@pytest.mark.parametrize("moneyness", MONEYNESS)
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_theta_matches_finite_difference(K, T, r, sigma, moneyness, option_type):
    S = K * moneyness
    eps = 1e-5
    price_up = bs_price(S, K, T+eps, r, sigma, option_type)
    price_down = bs_price(S, K, T-eps, r, sigma, option_type)
    numeric = -(price_up - price_down) / (2*eps)
    assert theta(S, K, T, r, sigma, option_type) == pytest.approx(numeric, abs=2e-7)

def test_call_put_delta_differ_by_one():
    S, K, T, r, sigma = 42, 40, 0.5, 0.10, 0.20
    diff = delta(S, K, T, r, sigma, "call") - delta(S, K, T, r, sigma, "put")
    assert diff == pytest.approx(1, abs=1e-15)

def test_gamma_always_non_negative():
    rng = random.Random(0)
    for _ in range(1000):
        S = rng.uniform(10, 200)
        K = rng.uniform(10, 200)
        T = rng.uniform(0.05, 3)
        r = rng.uniform(-0.01, 0.10)
        sigma = rng.uniform(0.05, 1)
        g = gamma(S, K, T, r, sigma)
        assert g >= 0, (S, K, T, r, sigma, g)

def test_delta_call_between_zero_and_one():
    rng = random.Random(0)
    option_type = "call"
    for _ in range(1000):
        S = rng.uniform(10, 200)
        K = rng.uniform(10, 200)
        T = rng.uniform(0.05, 3)
        r = rng.uniform(-0.01, 0.10)
        sigma = rng.uniform(0.05, 1)
        d = delta(S, K, T, r, sigma, option_type)
        assert 0 <= d <= 1, d

def test_delta_put_between_minus_one_and_zero():
    rng = random.Random(0)
    option_type = "put"
    for _ in range(1000):
        S = rng.uniform(10, 200)
        K = rng.uniform(10, 200)
        T = rng.uniform(0.05, 3)
        r = rng.uniform(-0.01, 0.10)
        sigma = rng.uniform(0.05, 1)
        d = delta(S, K, T, r, sigma, option_type)
        assert -1 <= d <= 0, d

def test_delta_near_one_for_big_S():
    K, T, r, sigma = 40, 0.5, 0.10, 0.20
    S = 200     # d1 ≈ 11.8, so N(d1) is 1.0 to double precision
    assert delta(S, K, T, r, sigma, "call") == pytest.approx(1, abs=1e-12)

def test_delta_near_zero_for_small_S():
    K, T, r, sigma = 40, 0.5, 0.10, 0.20
    S = 8       # d1 ≈ -11.0, so N(d1) is approximately 0
    assert delta(S, K, T, r, sigma, "call") == pytest.approx(0, abs=1e-12)

def test_invalid_option_type_raises_delta():
    with pytest.raises(ValueError):
        delta(42, 40, 0.5, 0.10, 0.20, "banana")

def test_vega_always_non_negative():
    rng = random.Random(0)
    for _ in range(1000):
        S = rng.uniform(10, 200)
        K = rng.uniform(10, 200)
        T = rng.uniform(0.05, 3)
        r = rng.uniform(-0.01, 0.10)
        sigma = rng.uniform(0.05, 1)
        v = vega(S, K, T, r, sigma)
        assert v >= 0, (S, K, T, r, sigma, v)

@pytest.mark.parametrize("S", [8, 200])
def test_vega_near_zero_for_big_S_or_small_S(S):
    K, T, r, sigma = 40, 0.5, 0.10, 0.20
    assert vega(S, K, T, r, sigma) == pytest.approx(0, abs=1e-12)

@pytest.mark.parametrize("row", REFERENCE)
def test_delta_match_quantlib_reference(row):
    # Reference values generated once with QuantLib 1.x (AnalyticEuropeanEngine,
    # Actual365Fixed, T = 146/365 = 0.4). Not imported by the project. Vega per 1.00 of sigma.
    got = delta(row["S"], row["K"], row["T"], row["r"], row["sigma"], row["option_type"])
    assert got == pytest.approx(row["delta"], rel=1e-12)

@pytest.mark.parametrize("row", REFERENCE)
def test_gamma_match_quantlib_reference(row):
    got = gamma(row["S"], row["K"], row["T"], row["r"], row["sigma"])
    assert got == pytest.approx(row["gamma"], rel=1e-12)

@pytest.mark.parametrize("row", REFERENCE)
def test_vega_match_quantlib_reference(row):
    # Vega per 1.00 of sigma.
    got = vega(row["S"], row["K"], row["T"], row["r"], row["sigma"])
    assert got == pytest.approx(row["vega"], rel=1e-12)

@pytest.mark.parametrize("row", REFERENCE)
def test_theta_match_quantlib_reference(row):
    got = theta(row["S"], row["K"], row["T"], row["r"], row["sigma"], row["option_type"])
    assert got == pytest.approx(row["theta"], rel=1e-12)
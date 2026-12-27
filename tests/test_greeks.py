import json
import random
from math import exp
from pathlib import Path

import pytest

from bs_price import bs_price
from greeks import delta, gamma, rho, theta, vega
from tests.cases import INVALID_INPUTS
from tests.grid import GRID, MONEYNESS
from tests.oracles import fd_delta, fd_gamma, fd_rho, fd_theta, fd_vega

LIMIT_K, LIMIT_T, LIMIT_R, LIMIT_SIGMA = 40, 0.5, 0.10, 0.20
DISCOUNTED_INTEREST = LIMIT_R * LIMIT_K * exp(-LIMIT_R * LIMIT_T)

FD_CASES = [
    # (name, analytic, oracle, eps, tolerance)
    ("delta", delta, fd_delta, 1e-4, {"abs": 1e-8}),
    ("gamma", lambda S, K, T, r, sigma, option_type: gamma(S, K, T, r, sigma), fd_gamma, 0.01, {"abs": 1e-6}),
    ("vega", lambda S, K, T, r, sigma, option_type: vega(S, K, T, r, sigma), fd_vega, 2e-6, {"rel": 1e-6}),
    ("theta", theta, fd_theta, 1e-5, {"abs": 2e-7}),
    ("rho", rho, fd_rho, 2e-6, {"rel": 3e-6})
]

GREEK_FUNCTIONS = [
    ("delta", delta, True),
    ("gamma", gamma, False),
    ("vega", vega, False),
    ("theta", theta, True),
    ("rho", rho, True),
]

TYPED_GREEKS = [delta, theta, rho]

REFERENCE_PATH = Path(__file__).parent / "data" / "quantlib_reference.json"
with open(REFERENCE_PATH) as f:
    REFERENCE = json.load(f)["points"]

def random_inputs(rng, r_range=(-0.01, 0.10)):
    """Return (S, K, T, r, sigma) drawn from rng."""
    S = rng.uniform(10, 200)
    K = rng.uniform(10, 200)
    T = rng.uniform(0.05, 3)
    r = rng.uniform(*r_range)
    sigma = rng.uniform(0.05, 1)
    return S, K, T, r, sigma

@pytest.mark.parametrize("name, analytic, oracle, eps, tol", FD_CASES, ids=[name[0] for name in FD_CASES])
@pytest.mark.parametrize("K, T, r, sigma", GRID)
@pytest.mark.parametrize("moneyness", MONEYNESS)
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_greek_matches_finite_difference(name, analytic, oracle, eps, tol, K, T, r, sigma, moneyness, option_type):
    S = K * moneyness
    expected = oracle(S, K, T, r, sigma, option_type, eps)
    actual = analytic(S, K, T, r, sigma, option_type)
    assert actual == pytest.approx(expected, **tol)

def test_call_put_delta_differ_by_one():
    S, K, T, r, sigma = 42, 40, 0.5, 0.10, 0.20
    diff = delta(S, K, T, r, sigma, "call") - delta(S, K, T, r, sigma, "put")
    assert diff == pytest.approx(1, abs=1e-15)

def test_gamma_always_non_negative():
    rng = random.Random(0)
    for _ in range(1000):
        S, K, T, r, sigma = random_inputs(rng)
        g = gamma(S, K, T, r, sigma)
        assert g >= 0, (S, K, T, r, sigma, g)

def test_delta_call_between_zero_and_one():
    rng = random.Random(0)
    option_type = "call"
    for _ in range(1000):
        S, K, T, r, sigma = random_inputs(rng)
        d = delta(S, K, T, r, sigma, option_type)
        assert 0 <= d <= 1, d

def test_delta_put_between_minus_one_and_zero():
    rng = random.Random(0)
    option_type = "put"
    for _ in range(1000):
        S, K, T, r, sigma = random_inputs(rng)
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

@pytest.mark.parametrize("func", TYPED_GREEKS)
@pytest.mark.parametrize("overrides", [{}, {"T": 0}, {"sigma": 0}])
def test_greeks_rejects_invalid_option_type(func, overrides):
    params = dict(S=42, K=40, T=0.5, r=0.10, sigma=0.20, option_type="cal")
    params.update(overrides)
    with pytest.raises(ValueError, match="option_type"):
        func(**params)

def test_vega_always_non_negative():
    rng = random.Random(0)
    for _ in range(1000):
        S, K, T, r, sigma = random_inputs(rng)
        v = vega(S, K, T, r, sigma)
        assert v >= 0, (S, K, T, r, sigma, v)

@pytest.mark.parametrize("S", [8, 200])
def test_vega_near_zero_for_big_S_or_small_S(S):
    K, T, r, sigma = 40, 0.5, 0.10, 0.20
    assert vega(S, K, T, r, sigma) == pytest.approx(0, abs=1e-12)

@pytest.mark.parametrize(
        "option_type, S, expected", 
        [
            ("call", 200, -DISCOUNTED_INTEREST), 
            ("put", 6, DISCOUNTED_INTEREST),
        ],
    )
def test_theta_deep_in_the_money_limit(option_type, S, expected):
    K, T, r, sigma = 40, 0.5, 0.10, 0.20
    assert theta(S, K, T, r, sigma, option_type) == pytest.approx(expected, abs=1e-12)

@pytest.mark.parametrize(
        "option_type, S, expected", 
        [
            ("call", 6, 0), 
            ("put", 200, 0),
        ],
    )
def test_theta_deep_out_of_the_money_limit(option_type, S, expected):
    K, T, r, sigma = 40, 0.5, 0.10, 0.20
    assert theta(S, K, T, r, sigma, option_type) == pytest.approx(expected, abs=1e-12)

def test_theta_is_homogeneous_of_degree_one():
    rng = random.Random(0)
    for _ in range(1000):
        S, K, T, r, sigma = random_inputs(rng)
        lam = rng.uniform(0.5, 5)
        for option_type in ("call", "put"):
            base = theta(S, K, T, r, sigma, option_type)
            scaled = theta(lam*S, lam*K, T, r, sigma, option_type)
            assert scaled == pytest.approx(lam * base, rel=1e-12, abs=1e-12), (S, K, T, r, sigma, lam, option_type)

def test_theta_call_non_positive_for_non_negative_rate():
    rng = random.Random(0)
    for _ in range(1000):
        S, K, T, r, sigma = random_inputs(rng, r_range=(0, 0.10))
        value = theta(S, K, T, r, sigma, "call")
        assert value <= 0, f"positive theta at {S=}, {K=} {T=}, {r=}, {sigma=}, {value=}"

def test_theta_put_can_be_positive():
    S, K, T, r, sigma = 30, 40, 0.5, 0.10, 0.20
    assert theta(S, K, T, r, sigma, "put") > 0

@pytest.mark.parametrize("K, T, r, sigma", GRID)
@pytest.mark.parametrize("moneyness", MONEYNESS)
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_black_scholes_equation_holds(K, T, r, sigma, moneyness, option_type):
    S = K * moneyness

    residual = (
        theta(S, K, T, r, sigma, option_type)
        + 0.5 * sigma**2 * S**2 * gamma(S, K, T, r, sigma)
        + r * S * delta(S, K, T, r, sigma, option_type)
        - r * bs_price(S, K, T, r, sigma, option_type)
    )

    assert residual == pytest.approx(0, abs=3e-13)

@pytest.mark.parametrize("K, T, r, sigma", GRID)
@pytest.mark.parametrize("moneyness", MONEYNESS)
def test_theta_call_put_difference(K, T, r, sigma, moneyness):
    S = K * moneyness
    call = theta(S, K, T, r, sigma, option_type="call")
    put = theta(S, K, T, r, sigma, option_type="put")
    expected = -r * K * exp(-r * T)
    assert call - put == pytest.approx(expected, rel=1e-12)

@pytest.mark.parametrize("name, func, has_type", GREEK_FUNCTIONS)
@pytest.mark.parametrize("overrides, bad_arg", INVALID_INPUTS)
def test_greek_rejects_invalid_inputs(name, func, has_type, overrides, bad_arg):
    params = dict(S=42, K=40, T=0.5, r=0.10, sigma=0.20)
    if has_type:
        params["option_type"] = "call"
    params.update(overrides)
    with pytest.raises(ValueError, match=bad_arg):
        func(**params)

@pytest.mark.parametrize("row", REFERENCE)
def test_delta_matches_quantlib_reference(row):
    # Reference values generated once with QuantLib 1.x (AnalyticEuropeanEngine,
    # Actual365Fixed, T = 146/365 = 0.4). Not imported by the project. Vega per 1.00 of sigma.
    got = delta(row["S"], row["K"], row["T"], row["r"], row["sigma"], row["option_type"])
    assert got == pytest.approx(row["delta"], rel=1e-12)

@pytest.mark.parametrize("row", REFERENCE)
def test_gamma_matches_quantlib_reference(row):
    got = gamma(row["S"], row["K"], row["T"], row["r"], row["sigma"])
    assert got == pytest.approx(row["gamma"], rel=1e-12)

@pytest.mark.parametrize("row", REFERENCE)
def test_vega_matches_quantlib_reference(row):
    # Vega per 1.00 of sigma.
    got = vega(row["S"], row["K"], row["T"], row["r"], row["sigma"])
    assert got == pytest.approx(row["vega"], rel=1e-12)

@pytest.mark.parametrize("row", REFERENCE)
def test_theta_matches_quantlib_reference(row):
    got = theta(row["S"], row["K"], row["T"], row["r"], row["sigma"], row["option_type"])
    assert got == pytest.approx(row["theta"], rel=1e-12)

@pytest.mark.parametrize("row", REFERENCE)
def test_rho_matches_quantlib_reference(row):
    got = rho(row["S"], row["K"], row["T"], row["r"], row["sigma"], row["option_type"])
    assert got == pytest.approx(row["rho"], rel=1e-12)

@pytest.mark.parametrize("row", REFERENCE)
def test_price_matches_quantlib_reference(row):
    got = bs_price(row["S"],row["K"], row["T"], row["r"], row["sigma"], row["option_type"])
    assert got == pytest.approx(row["npv"], rel=1e-12)
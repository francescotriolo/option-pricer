import pytest
import random
from bs_price import bs_price
from greeks import delta, gamma

@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S", [30, 40, 42, 55])
def test_delta_matches_finite_difference(S, option_type):
    K, T, r, sigma = 40, 0.5, 0.10, 0.20
    eps = 1e-4
    price_up = bs_price(S+eps, K, T, r, sigma, option_type)
    price_down = bs_price(S-eps, K, T, r, sigma, option_type)
    numeric = (price_up - price_down) / (2 * eps)
    assert delta(S, K, T, r, sigma, option_type) == pytest.approx(numeric, abs=1e-8)

@pytest.mark.parametrize("S", [30, 40, 42, 55])
def test_gamma_matches_finite_difference(S):
    K, T, r, sigma = 40, 0.5, 0.10, 0.20
    option_type = "call"
    eps = 0.01
    price_up = bs_price(S+eps, K, T, r, sigma, option_type)
    price_down = bs_price(S-eps, K, T, r, sigma, option_type)
    price_mid = bs_price(S, K, T, r, sigma, option_type)
    numeric = (price_up - 2*price_mid + price_down) / (eps**2)
    assert gamma(S, K, T, r, sigma) == pytest.approx(numeric, abs=1e-6)

def test_call_put_delta_differ_by_one():
    S, K, T, r, sigma = 42, 40, 0.5, 0.10, 0.20
    diff = delta(S, K, T, r, sigma, "call") - delta(S, K, T, r, sigma, "put")
    assert diff == pytest.approx(1, abs=1e-6)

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

def test_delta_call_between_one_and_zero():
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

def test_delta_next_to_one_for_big_S():
    K, T, r, sigma = 40, 0.5, 0.10, 0.20
    S = 200 #d1 ≈ 11.8, so N(d1) is 1.0 to double precision
    assert delta(S, K, T, r, sigma, "call") == pytest.approx(1, abs=1e-12)

def test_delta_next_to_zero_for_small_S():
    K, T, r, sigma = 40, 0.5, 0.10, 0.20
    S = 8 #d1 ≈ -11.0, so N(d1) is approximately 0
    assert delta(S, K, T, r, sigma, "call") == pytest.approx(0, abs=1e-12)

def test_invalid_option_type_raises_delta():
    with pytest.raises(ValueError):
        delta(42, 40, 0.5, 0.10, 0.20, "banana")

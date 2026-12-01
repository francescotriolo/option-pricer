from scipy.stats import norm
from bs_price import compute_d1_d2
from math import sqrt

def delta(S, K, T, r, sigma, option_type="call"):
    d1, _ = compute_d1_d2(S, K, T, r, sigma)
    if option_type == "call":
        return norm.cdf(d1)
    if option_type == "put":
        return norm.cdf(d1) - 1
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

def gamma(S, K, T, r, sigma):
    d1, _ = compute_d1_d2(S, K, T, r, sigma)
    return (norm.pdf(d1)) / (sigma * S * sqrt(T))

def vega(S, K, T, r, sigma):
    d1, _ = compute_d1_d2(S, K, T, r, sigma)
    return S*sqrt(T)*norm.pdf(d1)
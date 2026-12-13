from scipy.stats import norm
from bs_price import compute_d1_d2
from math import sqrt, exp

def delta(S, K, T, r, sigma, option_type):
    d1, _ = compute_d1_d2(S, K, T, r, sigma)
    if option_type == "call":
        return norm.cdf(d1)
    elif option_type == "put":
        return norm.cdf(d1) - 1
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

def gamma(S, K, T, r, sigma):
    d1, _ = compute_d1_d2(S, K, T, r, sigma)
    return (norm.pdf(d1)) / (sigma*S*sqrt(T))

def vega(S, K, T, r, sigma):
    d1, _ = compute_d1_d2(S, K, T, r, sigma)
    return S*sqrt(T)*norm.pdf(d1)

def theta(S, K, T, r, sigma, option_type):
    d1, d2 = compute_d1_d2(S, K, T, r, sigma)
    decay = -(S*sigma*norm.pdf(d1))/(2*sqrt(T))
    if option_type == "call":
        return decay - r*K*exp(-r*T)*norm.cdf(d2)
    elif option_type == "put":
        return r*K*exp(-r*T)*norm.cdf(-d2)+decay
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

def rho(S, K, T, r, sigma, option_type):
    _, d2 = compute_d1_d2(S, K, T, r, sigma)
    if option_type == "call":
        return K*T*exp(-r*T)*norm.cdf(d2)
    elif option_type == "put":
        return -K*T*exp(-r*T)*(norm.cdf(-d2))
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
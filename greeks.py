from math import exp, sqrt

from scipy.stats import norm

from bs_price import compute_d1_d2, validate_market_inputs, validate_option_type


def delta(S, K, T, r, sigma, option_type):
    validate_market_inputs(S, K, T, sigma)
    validate_option_type(option_type)
    d1, _ = compute_d1_d2(S, K, T, r, sigma)
    if option_type == "call":
        return norm.cdf(d1)
    elif option_type == "put":
        return norm.cdf(d1) - 1

def gamma(S, K, T, r, sigma):
    validate_market_inputs(S, K, T, sigma)
    d1, _ = compute_d1_d2(S, K, T, r, sigma)
    return (norm.pdf(d1)) / (sigma*S*sqrt(T))

def vega(S, K, T, r, sigma):
    validate_market_inputs(S, K, T, sigma)
    d1, _ = compute_d1_d2(S, K, T, r, sigma)
    return S*sqrt(T)*norm.pdf(d1)

def theta(S, K, T, r, sigma, option_type):
    validate_market_inputs(S, K, T, sigma)
    validate_option_type(option_type)
    d1, d2 = compute_d1_d2(S, K, T, r, sigma)
    decay = -(S*sigma*norm.pdf(d1))/(2*sqrt(T))
    if option_type == "call":
        return decay - r*K*exp(-r*T)*norm.cdf(d2)
    elif option_type == "put":
        return r*K*exp(-r*T)*norm.cdf(-d2)+decay

def rho(S, K, T, r, sigma, option_type):
    validate_market_inputs(S, K, T, sigma)
    validate_option_type(option_type)
    _, d2 = compute_d1_d2(S, K, T, r, sigma)
    if option_type == "call":
        return K*T*exp(-r*T)*norm.cdf(d2)
    elif option_type == "put":
        return -K*T*exp(-r*T)*(norm.cdf(-d2))
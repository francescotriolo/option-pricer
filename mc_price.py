import numpy as np

from bs_price import validate_market_inputs, validate_option_type

def mc_price(S, K, T, r, sigma, option_type, n_paths, seed):
    """Return (price, standard_error) of a European option."""
    validate_market_inputs(S, K, T, sigma)
    validate_option_type(option_type)

    if n_paths < 2:
        raise ValueError(f"n_paths must be at least 2, got {n_paths!r}")

    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths)

    S_T = S * np.exp((r - sigma**2/2) * T + sigma * np.sqrt(T) * z)

    if option_type == "call":
        payoff = np.maximum(S_T - K, 0)
    elif option_type == "put":
        payoff = np.maximum(K - S_T, 0)
    
    discounted = payoff * np.exp(-r*T)
    price = np.mean(discounted)
    std_error = discounted.std(ddof=1) / np.sqrt(n_paths)

    return price, std_error
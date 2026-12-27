from bs_price import bs_price


def fd_delta(S, K, T, r, sigma, option_type, eps):
    price_up = bs_price(S+eps, K, T, r, sigma, option_type)
    price_down = bs_price(S-eps, K, T, r, sigma, option_type)
    numeric = (price_up - price_down) / (2*eps)
    return numeric

def fd_gamma(S, K, T, r, sigma, option_type, eps):
    price_up = bs_price(S+eps, K, T, r, sigma, option_type)
    price_down = bs_price(S-eps, K, T, r, sigma, option_type)
    price_mid = bs_price(S, K, T, r, sigma, option_type)
    numeric = (price_up - 2*price_mid + price_down) / (eps**2)
    return numeric

def fd_vega(S, K, T, r, sigma, option_type, eps):
    price_up = bs_price(S, K, T, r, sigma+eps, option_type)
    price_down = bs_price(S, K, T, r, sigma-eps, option_type)
    numeric = (price_up - price_down) / (2*eps)
    return numeric

def fd_theta(S, K, T, r, sigma, option_type, eps):
    price_up = bs_price(S, K, T+eps, r, sigma, option_type)
    price_down = bs_price(S, K, T-eps, r, sigma, option_type)
    numeric = -(price_up - price_down) / (2*eps)
    return numeric

def fd_rho(S, K, T, r, sigma, option_type, eps):
    price_up = bs_price(S, K, T, r+eps, sigma, option_type)
    price_down = bs_price(S, K, T, r-eps, sigma, option_type)
    numeric = (price_up - price_down) / (2*eps)
    return numeric
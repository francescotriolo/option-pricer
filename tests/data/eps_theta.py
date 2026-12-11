from itertools import product
from greeks import theta
from bs_price import bs_price

# eps_list = [1e-2, 1e-3, 2e-3, 1e-4, 2e-4, 3e-4, 5e-4, 1e-5, 1e-6, 1e-7]

eps = 5e-4

GRID =[(40, 0.5, 0.10, 0.20),
    (50, 0.3, 0.02, 0.30),
    (70, 2.0, 0.05, 0.10),
    (100, 2.0, 0.03, 0.35),
    (50, 0.8, 0.05, 0.25),
    (60, 0.35, 0.06, 0.40)]

MONEYNESS = [0.75, 1.0, 1.05, 1.4]

max_abs_err = 0
max_rel_err = 0
min_abs_theta = float("inf")

for (T, K, r, sigma), m, option_type in product(GRID, MONEYNESS, ["call", "put"]):
    S = K * m
    analytic = theta(S, K, T, r, sigma, option_type)
    price_up = bs_price(S, K, T+eps, r, sigma, option_type)
    price_down = bs_price(S, K, T-eps, r, sigma, option_type)
    numeric = -(price_up - price_down) / (2*eps)
    abs_err = abs(analytic - numeric)
    rel_err = abs_err / abs(analytic)
    max_err = max(max_err, abs(analytic - numeric))
print(eps, max_err)
"""Calibrate the finite-difference step (eps) and the test tolerances for one Greek.

Usage (from the project root):
    PYTHONPATH=. python scripts/calibrate_tolerances.py

How to use it for a new Greek: fill in the CONFIG section only
(GREEK_KEY, EPS_LIST, analytic, numeric). The rest is generic.

What it prints:
  1. a table eps -> max absolute error over the whole grid (look for the bottom of the "U");
  2. at the best eps: max abs error, max rel error, min |value|, and the worst point;
  3. the same comparison against the QuantLib reference file, if it contains GREEK_KEY.
"""
import json
from itertools import product
from pathlib import Path

from bs_price import bs_price  # noqa: F401  (used by your numeric oracle)
from greeks import theta       # TODO: import the Greek(s) you need
from tests.grid import GRID, MONEYNESS

# ----------------------------- CONFIG -----------------------------
GREEK_KEY = "theta"          # key used in tests/data/quantlib_reference.json
EPS_LIST = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
REL_FLOOR = 1e-2             # points with |analytic| below this are excluded from max rel error
REFERENCE_PATH = Path("tests/data/quantlib_reference.json")


def analytic(S, K, T, r, sigma, option_type):
    """Your closed-form Greek. Adapt the call if it has no option_type."""
    return theta(S, K, T, r, sigma, option_type)


def numeric(S, K, T, r, sigma, option_type, eps):
    """Finite-difference oracle built ONLY from bs_price (never from your Greek).

    Reminders: delta/vega/rho are central first differences, gamma is the
    second difference / eps**2, theta is -(V(T+eps) - V(T-eps)) / (2*eps).
    Mind the parentheses: / (2 * eps), not / 2 * eps.
    """
    price_up = bs_price(S, K, T+eps, r, sigma, option_type)
    price_down = bs_price(S, K, T-eps, r, sigma, option_type)
    numeric = -(price_up - price_down) / (2*eps)
    return numeric
    raise NotImplementedError("write the oracle for your Greek here")
# ------------------------------------------------------------------


def grid_points():
    for (K, T, r, sigma), m, option_type in product(GRID, MONEYNESS, ["call", "put"]):
        yield m * K, K, T, r, sigma, option_type


def compare(pairs):
    """pairs: iterable of (point, analytic_value, reference_value)."""
    max_abs, max_rel, min_abs_val = 0.0, 0.0, float("inf")
    worst_point = None
    for point, a, ref in pairs:
        abs_err = abs(a - ref)
        min_abs_val = min(min_abs_val, abs(a))
        if abs_err > max_abs:
            max_abs, worst_point = abs_err, point
        if abs(a) > REL_FLOOR:
            max_rel = max(max_rel, abs_err / abs(a))
    return max_abs, max_rel, min_abs_val, worst_point


def main():
    print(f"== {GREEK_KEY}: eps scan (max abs error over the grid) ==")
    scan = {}
    for eps in EPS_LIST:
        pairs = [(p, analytic(*p), numeric(*p, eps)) for p in grid_points()]
        scan[eps] = compare(pairs)
        print(f"{eps:>8g}  {scan[eps][0]:.3e}")
    best_eps = min(scan, key=lambda e: scan[e][0])
    print(f"\nbottom of the U: eps = {best_eps:g}  (refine with values around it if needed)")

    max_abs, max_rel, min_abs_val, worst = scan[best_eps]
    print(f"\n== finite differences at eps = {best_eps:g} ==")
    print(f"max abs err   = {max_abs:.3e}   -> abs tolerance ~ 100x = {100 * max_abs:.1e}")
    print(f"max rel err   = {max_rel:.3e}   -> rel tolerance ~ 100x = {100 * max_rel:.1e}"
          f"   (only |value| > {REL_FLOOR:g})")
    print(f"min |value|   = {min_abs_val:.3e}   (if close to 0, you need an abs floor)")
    print(f"worst point   = (S, K, T, r, sigma, type) {worst}")

    if REFERENCE_PATH.exists():
        rows = json.loads(REFERENCE_PATH.read_text())["points"]
        rows = [row for row in rows if GREEK_KEY in row]
        if rows:
            pairs = []
            for row in rows:
                p = (row["S"], row["K"], row["T"], row["r"], row["sigma"], row["option_type"])
                pairs.append((p, analytic(*p), row[GREEK_KEY]))
            max_abs, max_rel, min_abs_val, worst = compare(pairs)
            print(f"\n== against QuantLib reference ({len(rows)} rows) ==")
            print(f"max abs err   = {max_abs:.3e}")
            print(f"max rel err   = {max_rel:.3e}")
            print(f"min |value|   = {min_abs_val:.3e}")
            print(f"worst point   = {worst}")


if __name__ == "__main__":
    main()
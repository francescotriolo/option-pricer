# Option Pricer
![tests](https://github.com/francescotriolo/option-pricer/actions/workflows/tests.yml/badge.svg)

A Black-Scholes pricer for European calls and puts, with analytic Greeks, built from scratch to understand how an option's price responds to changes in the market. It is a learning project, not production software: it ignores dividends and market data, and some edge cases are still unhandled (see Limits). Within its model, the numbers are checked against independent sources (see below).

## Features
- Black-Scholes pricing for European calls and puts (`bs_price.py`)
- Analytic Greeks (`greeks.py`), returned in raw units: vega per 1.00 of sigma, theta per year, rho per 1.00 of r
- Every Greek is checked against finite differences, QuantLib reference values, limiting cases and the Black-Scholes equation itself
- Input validation (`ValueError` on non-positive `S` or `K`, negative `T` or `sigma`, unknown `option_type`) and explicit handling of `T = 0` and `sigma = 0` in the price

## Usage
Requires Python 3.12. Set up a virtual environment and install the dependencies:

```bash
git clone https://github.com/francescotriolo/option-pricer.git
cd option-pricer
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the tests from the project root (the imports assume it):

```bash
python -m pytest
```

QuantLib is not needed to run the tests: the reference values are committed in `tests/data/quantlib_reference.json`. To regenerate them, install QuantLib and run `scripts/generate_quantlib_reference.py`.

Example, run from the project root (Hull's textbook example, *Options, Futures and Other Derivatives*):

```python
from bs_price import bs_price
from greeks import delta

# S=42, K=40, T=0.5, r=0.10, sigma=0.20
price = bs_price(S=42, K=40, T=0.5, r=0.10, sigma=0.20, option_type="call")
print(price)  # about 4.759

d = delta(S=42, K=40, T=0.5, r=0.10, sigma=0.20, option_type="call")
print(d)  # about 0.779
```

## How I verified the numbers
Five checks, each with a known blind spot.

| Technique | What it catches | What it misses |
|---|---|---|
| Finite differences | Wrong Greek formulas: each analytic Greek is compared with a numerical derivative of the price | Errors in the price itself (the oracle is built from it); bugs that stay hidden at unlucky parameter points (e.g. r = σ²/2) |
| QuantLib reference values | Implementation errors in prices and Greeks, via an independent implementation that shares none of my code | Anything outside the model (both use Black-Scholes); only 5 reference points |
| Deep ITM/OTM limits | Wrong signs, missing discount factors | Errors in constant factors (e.g. a missing 2) |
| Homogeneity | Missing S or K in a formula | Constant factors, swapped d1/d2 |
| Black-Scholes equation | Greeks that don't fit together | Not independent for theta (theta was derived from the same equation) |

The parameter grids are chosen so that bugs cannot hide. For example, with r = σ²/2 the finite-difference tests for vega and gamma did not notice a sign error on r in d1 at the at-the-money point, so no row of the grid has r = σ²/2 anymore.

Test tolerances are measured, not guessed: a dedicated script computes the maximum error over the whole grid and I keep about 100× of margin (for example delta: step 1e-4, absolute tolerance 1e-8).

I also tampered with the formulas on purpose, writing down which tests should turn red before running them. For example, removing the factor 2 in theta turned the finite-difference, QuantLib and Black-Scholes-equation tests red, while the limit and homogeneity tests stayed green, as the table predicts.

Input validation has its own tests: every invalid parameter is checked, including combinations with `T = 0` and `sigma = 0`, to make sure the validation runs before any division by zero.

Most blind spots are covered by another technique; what no check covers is the model itself (see Limits).

## Limits
- Greeks at `T = 0` or `sigma = 0` are not handled (division by zero), even though the price is
- `r` is not validated (it can legitimately be negative)
- `nan` inputs pass validation, because every comparison with `nan` is false
- `option_type` is case-sensitive (`"Call"` is rejected)
- Constant volatility (no smile) and constant interest rate
- No dividends
- European options only

## Roadmap
- [x] Greeks (delta, gamma, vega, theta, rho)
- [x] Numerical check of the Black-Scholes equation
- [x] Edge cases for the price (`T = 0`, `sigma = 0`) and input validation
- [ ] Greeks at `T = 0` and `sigma = 0`
- [ ] Monte Carlo pricing
- [ ] Binomial tree (American options)
- [ ] Implied volatility
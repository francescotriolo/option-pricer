from math import log, sqrt, exp
from scipy.stats import norm

def compute_d1_d2(S, K, T, r, sigma):
	d1 = ((log(S / K) + ((r + ((sigma**2)/2)) * T))) / (sigma * sqrt(T))
	d2 = d1 - sigma * sqrt(T)
	return d1, d2

def bs_price(S, K, T, r, sigma, option_type="call"):
	d1, d2 = compute_d1_d2(S, K, T, r, sigma)
	call = S * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)
	if option_type == "call":
		return call
	elif option_type == "put":
		return call - (S - K * exp(-r * T))
	else:
		raise ValueError("option_type must be 'call' or 'put'")

def test(S, K, T, r, sigma):
	diff1 = bs_price(S, K, T, r, sigma, option_type="call") - bs_price(S, K, T, r, sigma, tipo="put")
	diff2 = S - K * exp(-r * T)
	return diff1, diff2

if __name__ == "__main__":
	print(bs_price(42, 40, 0.5, 0.10, 0.20, "call"))
	print(bs_price(42, 40, 0.5, 0.10, 0.20, "put"))
	print(compute_d1_d2(42, 40, 0.5, 0.10, 0.20))
	print(test(80, 67, 0.7, 0.10, 0.30))
	print(test(100, 20, 0.2, 0.10, 0.15))
	print(test(10, 50, 0.5, 0.20, 0.4))
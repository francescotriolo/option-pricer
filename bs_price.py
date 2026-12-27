from math import exp, log, sqrt

from scipy.stats import norm


def validate_market_inputs(S, K, T, sigma):
	if S <= 0:
		raise ValueError(f"S must be strictly greater than zero, got {S!r}")
	if K <= 0:
		raise ValueError(f"K must be strictly greater than zero, got {K!r}")
	if T < 0:
		raise ValueError(f"T must be greater than or equal to zero, got {T!r}")
	if sigma < 0:
		raise ValueError(f"sigma must be greater than or equal to zero, got {sigma!r}")

def validate_option_type(option_type):
	if option_type not in ("call", "put"):
			raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
	

def compute_d1_d2(S, K, T, r, sigma):
	d1 = ((log(S / K) + ((r + ((sigma**2)/2)) * T))) / (sigma * sqrt(T))
	d2 = d1 - sigma * sqrt(T)
	return d1, d2

def bs_price(S, K, T, r, sigma, option_type):
	validate_market_inputs(S, K, T, sigma)
	validate_option_type(option_type)
	if T == 0:
		if option_type == "call":
			return max(S-K, 0)
		if option_type == "put":
			return max(K-S, 0)
	elif sigma == 0:
		if option_type == "call":
			return max(S-K*exp(-r*T), 0)
		if option_type == "put":
			return max(K*exp(-r*T)-S, 0)
	else:	
		d1, d2 = compute_d1_d2(S, K, T, r, sigma)
		call = S * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)
		if option_type == "call":
			return call
		elif option_type == "put":
			return call - (S - K * exp(-r * T))

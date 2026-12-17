from math import log, sqrt, exp
from scipy.stats import norm

def compute_d1_d2(S, K, T, r, sigma):
	d1 = ((log(S / K) + ((r + ((sigma**2)/2)) * T))) / (sigma * sqrt(T))
	d2 = d1 - sigma * sqrt(T)
	return d1, d2

def bs_price(S, K, T, r, sigma, option_type):
	if T == 0:
		if option_type == "call":
			return max(S-K, 0)
		if option_type == "put":
			return max(K-S, 0)
		else:
			raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
	elif sigma == 0:
		if option_type == "call":
			return max(S-K*exp(-r*T), 0)
		if option_type == "put":
			return max(K*exp(-r*T)-S, 0)
		else:
			raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
	else:	
		d1, d2 = compute_d1_d2(S, K, T, r, sigma)
		call = S * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)
		if option_type == "call":
			return call
		elif option_type == "put":
			return call - (S - K * exp(-r * T))
		else:
			raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
	
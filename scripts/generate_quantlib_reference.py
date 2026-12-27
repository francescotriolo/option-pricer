import json
from itertools import product

import QuantLib as ql

today = ql.Date(15, 1, 2026)
ql.Settings.instance().evaluationDate = today

params = [(90, 100, 30, 0.01, 0.45),
          (130, 100, 548, 0.06, 0.15),
          (100, 100, 91, 0.03, 0.12),
          (50, 55, 200, -0.005, 0.30),
          (25, 20, 91, 0.04, 0.90)]

option_types = [("call", ql.Option.Call), ("put", ql.Option.Put)]
         
dc = ql.Actual365Fixed()
cal = ql.NullCalendar()

rows = []
for (S, K, days, r, sigma), (label, kind) in product(params, option_types):
    maturity = today + days
    T = days / 365        
    dc = ql.Actual365Fixed()
    cal = ql.NullCalendar()
    option = ql.EuropeanOption(ql.PlainVanillaPayoff(kind, K), ql.EuropeanExercise(maturity))
    spot = ql.QuoteHandle(ql.SimpleQuote(S))
    rate = ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc))
    div = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, dc))
    vol = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, cal, sigma, dc))
    process = ql.BlackScholesMertonProcess(spot, div, rate, vol)
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    rows.append({
        "S": S, "K": K, "days": days, "T": days / 365, "r": r, "sigma": sigma,
        "option_type": label,
        "delta": option.delta(), "gamma": option.gamma(), "vega": option.vega(), 
        "theta": option.theta(), "rho": option.rho(), "npv": option.NPV(),
    })

output = {
    "quantlib_version": ql.__version__,
    "day_count": "Actual365Fixed",
    "units": "vega per 1.00 of sigma; theta per year; rho per 1.00 of r",
    "points": rows,
}
with open("tests/data/quantlib_reference.json", "w") as f:
    json.dump(output, f, indent=2)
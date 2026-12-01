GRID =[(40, 0.5, 0.10, 0.20),
    (50, 0.3, 0.02, 0.30),
    (70, 2.0, 0.05, 0.10),
    (100, 2.0, 0.03, 0.35),
    (50, 0.8, 0.05, 0.25),
    (60, 0.35, 0.06, 0.40)]

MONEYNESS = [0.75, 1.0, 1.05, 1.4]

def test_grid_has_no_special_cases():
    for K, T, r, sigma in GRID:
        assert abs(r - sigma**2 / 2) > 0.001
        assert T != 1 and sigma != 1 and r != 0
from tests.grid import GRID


def test_grid_has_no_special_cases():
    for K, T, r, sigma in GRID:
        assert abs(r - sigma**2 / 2) > 0.001
        assert T != 1 and sigma != 1 and r != 0
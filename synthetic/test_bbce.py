"""Checks of the concordance error and BB-CE on reference cases (python test_bbce.py)."""
import numpy as np
import msmetrics as M
import common as C

rng = np.random.default_rng(0)
T = 20000


def E(y, yh):
    sk = M.band_skill(y[None], yh[None])
    return float(C.concordance_error(sk)[0]), sk


def test_reference_values():
    y = rng.standard_normal((T, 4)); y -= y.mean(0)
    assert abs(E(y, y)[0]) < 1e-12                                      # perfect -> 0
    assert abs(E(y, np.zeros_like(y) + y.mean(0))[0] - 1) < 1e-12        # missing band -> 1
    assert abs(E(y, rng.standard_normal((T, 4)))[0] - 1) < 0.03          # uncorrelated, same variance -> 1
    assert abs(E(y, y + 50 * rng.standard_normal((T, 4)))[0] - 1) < 1e-3  # noise-dominated -> 1
    assert abs(E(y, -y)[0] - 2) < 1e-12                                  # anti-phase -> 2


def test_relation_and_bounds():
    y = rng.standard_normal((T, 3))
    for a, s, b in [(0.3, 0.5, 0.0), (2.0, 1.0, 0.4), (1.0, 3.0, -1.0)]:
        yh = a * y + s * rng.standard_normal((T, 3)) + b
        e, sk = E(y, yh)
        assert 0 <= e <= 2
        assert abs(e - sk["nmse"][0] / (1 + sk["r"][0] ** 2 + sk["bias2"][0])) < 1e-12
        assert abs(e - C.ce_from_scores(sk["nmse"], sk["r"], sk["rho"])[0]) < 1e-9


def test_symmetry_r_inverse():
    for rho in [0.9, 0.5, 0.0]:
        for r in [0.2, 0.5, 2.0]:
            f = lambda rr: (1 + rr ** 2 - 2 * rr * rho) / (1 + rr ** 2)
            assert abs(f(r) - f(1 / r)) < 1e-12
            assert f(1.0) <= f(r) + 1e-12                                # damping not rewarded


if __name__ == "__main__":
    for f in [test_reference_values, test_relation_and_bounds, test_symmetry_r_inverse]:
        f(); print("ok", f.__name__)

"""HC and friends on the Gaussian rare/weak model, where the answer is known.

X_i ~ (1 - eps) N(0, 1) + eps N(tau, 1), eps = n^-theta, tau = sqrt(2 r log n).
"""

import numpy as np
from scipy import stats

from detection.hc import bh_select, hc_select, higher_criticism, min_p, storey_fraction


def draw(n, theta, r, rng):
    m = max(1, round(n ** (1 - theta)))
    labels = np.zeros(n, bool)
    labels[rng.choice(n, m, replace=False)] = True
    x = rng.standard_normal(n) + labels * np.sqrt(2 * r * np.log(n))
    return stats.norm.sf(x), labels


def power(n, theta, r, reps=300, seed=0):
    rng = np.random.default_rng(seed)
    null = [higher_criticism(rng.uniform(size=n))[0] for _ in range(reps)]
    crit = np.quantile(null, 0.95)
    alt = [higher_criticism(draw(n, theta, r, rng)[0])[0] for _ in range(reps)]
    return np.mean(np.array(alt) > crit)


def test_hc_detects_above_boundary_not_below():
    # theta = 0.6: detection boundary rho*(0.6) = 0.1; draw well above and well below.
    n = 5000
    assert power(n, 0.6, r=0.6) > 0.9
    assert power(n, 0.6, r=0.01) < 0.2


def test_hc_threshold_localizes_strong_signal():
    rng = np.random.default_rng(1)
    p, labels = draw(5000, 0.5, 3.0, rng)
    sel = hc_select(p)
    recall = sel[labels].mean()
    assert recall > 0.9


def test_bh_controls_fdr():
    rng = np.random.default_rng(2)
    fdp = []
    for _ in range(200):
        p, labels = draw(2000, 0.5, 1.5, rng)
        sel = bh_select(p, q=0.1)
        fdp.append((sel & ~labels).sum() / max(1, sel.sum()))
    assert np.mean(fdp) < 0.12


def test_min_p_is_uniform_under_null():
    rng = np.random.default_rng(3)
    ps = [min_p(rng.uniform(size=50)) for _ in range(4000)]
    assert abs(np.mean(np.array(ps) < 0.05) - 0.05) < 0.015


def test_storey_fraction_is_close_in_dense_strong_case():
    rng = np.random.default_rng(4)
    p, labels = draw(20000, 0.2, 4.0, rng)
    assert abs(storey_fraction(p) - labels.mean()) < 0.03

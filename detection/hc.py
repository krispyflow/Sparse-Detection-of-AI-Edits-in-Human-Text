"""Aggregate p-values within a document: detection, localization, fraction.

All functions take the n sentence p-values of one document. They know
nothing about language models, so they are unit-tested against the Gaussian
rare/weak model in tests/test_hc.py.
"""

import numpy as np
from scipy import stats


def higher_criticism(p, alpha0=0.5, plus=True):
    """Donoho-Jin HC*. Returns (HC, threshold p_(i*)).

    plus=True restricts to p_(i) >= 1/n (HC+), which tames the heavy right
    tail of HC under the null when one p-value is tiny.
    """
    p = np.sort(np.clip(np.asarray(p, float), 1e-300, 1 - 1e-12))
    n = len(p)
    i = np.arange(1, n + 1)
    hc = np.sqrt(n) * (i / n - p) / np.sqrt(p * (1 - p))
    ok = i <= max(1, int(alpha0 * n))
    if plus:
        ok &= p >= 1 / n
    if not ok.any():
        return 0.0, 0.0
    j = np.flatnonzero(ok)[np.argmax(hc[ok])]
    return float(hc[j]), float(p[j])


def hc_select(p, **kw):
    """Localization by HC thresholding: flag sentences with p <= p_(i*)."""
    _, t = higher_criticism(p, **kw)
    return np.asarray(p) <= t


def min_p(p):
    """Exact null p-value of the minimum of n independent uniforms."""
    p = np.asarray(p, float)
    return float(1 - (1 - p.min()) ** len(p))


def stouffer(p):
    """Sum test: sum of z-scores / sqrt(n). Large under dense, weak signal."""
    z = stats.norm.isf(np.asarray(p, float))
    return float(z.sum() / np.sqrt(len(z)))


def bh_select(p, q=0.1):
    """Benjamini-Hochberg at level q."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    passed = np.flatnonzero(p[order] <= q * np.arange(1, n + 1) / n)
    sel = np.zeros(n, bool)
    if len(passed):
        sel[order[:passed[-1] + 1]] = True
    return sel


def storey_fraction(p, lam=0.5):
    """Estimate the non-null fraction eps as 1 - pi0 (Storey, 2002)."""
    p = np.asarray(p, float)
    pi0 = min(1.0, (p > lam).mean() / (1 - lam))
    return 1 - pi0

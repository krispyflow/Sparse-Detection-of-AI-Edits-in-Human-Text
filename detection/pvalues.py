"""Sentence scores -> p-values against a held-out human null.

Scores depend on sentence length, so they are first residualized on log(ntok)
using a linear fit on the null sentences. A test sentence's p-value is its
tail rank among null residuals: p = (1 + #{null >= s}) / (N + 1).
z = Phi^{-1}(1 - p) is kept for estimating the mean shift tau.

`empirical_null` is Efron's correction: re-centre and re-scale z by the
centre of the test distribution itself, which absorbs a global shift between
the null corpus and the test corpus (different sites, eras, authors).
"""

import numpy as np
from scipy import stats


class NullCalibrator:
    def __init__(self, null_scores, null_ntok, tail="upper"):
        """tail="upper": edits raise the score; "lower": edits lower it. Fix the
        tail per detector before looking at test data (or on a separate split)."""
        self.sign = {"upper": 1.0, "lower": -1.0}[tail]
        x = np.log(np.asarray(null_ntok, float))
        self.coef = np.polyfit(x, np.asarray(null_scores, float), 1)
        self.null = np.sort(self._resid(null_scores, null_ntok))

    def _resid(self, scores, ntok):
        return self.sign * (np.asarray(scores, float) - np.polyval(self.coef, np.log(np.asarray(ntok, float))))

    def pvalues(self, scores, ntok):
        r = self._resid(scores, ntok)
        n_ge = len(self.null) - np.searchsorted(self.null, r, side="left")
        return (1 + n_ge) / (len(self.null) + 1)


def p_to_z(p, n_null=None):
    """z = Phi^{-1}(1 - p). Empirical p-values can equal 1; clip to keep z finite."""
    p = np.asarray(p, float)
    if n_null is not None:
        p = np.clip(p, 0.5 / (n_null + 1), 1 - 0.5 / (n_null + 1))
    return stats.norm.isf(p)


def empirical_null(z):
    """Return (mu0, sigma0) from the central bulk of z (median, IQR / 1.349)."""
    z = np.asarray(z, float)
    q25, q50, q75 = np.percentile(z, [25, 50, 75])
    return q50, (q75 - q25) / 1.349

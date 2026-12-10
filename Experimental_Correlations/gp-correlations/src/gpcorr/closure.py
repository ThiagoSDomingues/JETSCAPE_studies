"""Closure tests: does the method recover a known uncorrelated fraction?

Pseudo-data are generated on the *same* x grid and error bars as the real
data, around a smooth truth (by default the GP fit of the real data), with a
chosen true r and correlation shape. Refitting them shows the bias and spread
of r_hat, and lets you translate an observed r_hat into the range of true r
compatible with it (:func:`calibrate`).

Typical findings: for smooth correlations r_hat is nearly unbiased (a few
percent low with few points, the usual maximum-likelihood variance bias). Correlated
errors that vary on the scale of the point spacing look like noise and bias
r_hat UPWARD; if such short-range correlations cannot be excluded, read r_hat
as an upper bound.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import infer_r, _Problem
from .covariance import correlation_matrix

__all__ = ["simulate", "closure_test", "calibrate", "CalibrationResult"]


def simulate(truth, sigma, r, shape="full", u=None, length=0.5, sigma_known=None, size=None, rng=None):
    """Draw pseudo-data truth + noise with Sigma = D[(1-r^2)rho + r^2 I]D (+ known)."""
    rng = np.random.default_rng(rng)
    truth = np.asarray(truth, float)
    sigma = np.asarray(sigma, float)
    n = len(truth)
    u = np.linspace(0, 1, n) if u is None else np.asarray(u, float)
    rho = correlation_matrix(u, shape, length)
    S = np.outer(sigma, sigma) * ((1 - r ** 2) * rho + r ** 2 * np.eye(n))
    if sigma_known is not None:
        S = S + np.diag(np.asarray(sigma_known, float) ** 2)
    w, V = np.linalg.eigh(S)
    L = V * np.sqrt(np.clip(w, 0, None))
    shp = (n,) if size is None else (size, n)
    z = rng.standard_normal(shp)
    return truth + z @ L.T


def _fast_rhat(template, y):
    """Joint ML fit of r on pseudo-data y, reusing a fitted result's settings."""
    t = template
    yt = np.log(y) if t.log_y else y
    s = t.sigma / y if t.log_y else t.sigma
    sk = None if t.sigma_known is None else (t.sigma_known / y if t.log_y else t.sigma_known)
    center, scale = float(np.mean(yt)), float(np.std(yt)) or 1.0
    p = _Problem(t.u, (yt - center) / scale, s / scale,
                 np.zeros_like(s) if sk is None else sk / scale,
                 t.kernel, t._prob._deg, t.min_length, t._prob.max_length)
    return p.fit_free()


def closure_test(result, r_true, shape="full", length=0.5, n_rep=50, truth=None, rng=0):
    """Refit ``n_rep`` pseudo-data sets with known ``r_true``; return the array of r_hat.

    Parameters
    ----------
    result : RHatResult
        Fit to the real data; supplies x grid, errors, kernel, transforms.
    r_true : float
        Uncorrelated fraction used to generate the pseudo-data.
    shape, length : correlation shape of the correlated part (see covariance).
    truth : array_like, optional
        Smooth truth (default: the GP fit ``result.smooth()``).
    """
    rng = np.random.default_rng(rng)
    truth = result.smooth() if truth is None else np.asarray(truth, float)
    ys = simulate(truth, result.sigma, r_true, shape, result.u, length, result.sigma_known, size=n_rep, rng=rng)
    if result.log_y:
        ys = np.clip(ys, 1e-12 * np.abs(truth).max(), None)
    return np.array([_fast_rhat(result, y) for y in ys])


@dataclass
class CalibrationResult:
    """Distribution of r_hat versus true r, and the range of true r compatible with the data."""

    r_true: np.ndarray
    shapes: tuple
    quantiles: dict          # shape -> (len(r_true), 3) array of 16/50/84% of r_hat
    observed: float
    compatible: dict         # shape -> (lo, hi) true-r range whose 16-84% band contains the observed r_hat

    def summary(self):
        lines = [f"calibration of r_hat = {self.observed:.3f}"]
        for s in self.shapes:
            q = self.quantiles[s]
            lines.append(f"  shape {s}:")
            for r, (a, b, c) in zip(self.r_true, q):
                lines.append(f"    true r = {r:.2f}:  r_hat median {b:.3f}  (68%: {a:.3f}-{c:.3f})")
            lo, hi = self.compatible[s]
            lines.append(f"    -> true r compatible with the observation (68% belt): "
                         + ("none in the scanned range" if lo is None else f"{lo:.2f} - {hi:.2f}"))
        return "\n".join(lines)

    def __str__(self):
        return self.summary()

    def plot(self, **kw):
        from .plotting import plot_calibration
        return plot_calibration(self, **kw)


def calibrate(result, r_true=(0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0), shapes=("full", "rbf"), length=0.5,
              n_rep=40, rng=0):
    """Closure tests over a grid of true r, and the 68% confidence belt.

    The true values of r "compatible" with the observed r_hat are those whose
    16-84% band of simulated r_hat contains it (a Neyman-type construction).
    Cost: len(r_true) * len(shapes) * n_rep fits.
    """
    r_true = np.asarray(r_true, float)
    quant, comp = {}, {}
    for k, s in enumerate(shapes):
        q = np.array([np.percentile(closure_test(result, r, s, length, n_rep, rng=rng + 1000 * k + i), [16, 50, 84])
                      for i, r in enumerate(r_true)])
        quant[s] = q
        # interpolate the 16% and 84% bands on a fine grid of true r
        rf = np.linspace(r_true.min(), r_true.max(), 2000)
        lo_b, hi_b = np.interp(rf, r_true, q[:, 0]), np.interp(rf, r_true, q[:, 2])
        ok = (lo_b <= result.rhat) & (result.rhat <= hi_b)
        comp[s] = (float(rf[ok].min()), float(rf[ok].max())) if ok.any() else (None, None)
    return CalibrationResult(r_true, tuple(shapes), quant, result.rhat, comp)

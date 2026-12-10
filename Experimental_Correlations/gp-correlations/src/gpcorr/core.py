"""Gaussian-process inference of the uncorrelated fraction of experimental errors.

Model
-----
For one data set (one observable measured at several values of a smooth
variable x, e.g. centrality or multiplicity) with published errors sigma_i,

    y_i = f(x_i) + eps_i,
    f   ~ GP(polynomial mean, k_{A,L}),
    eps_i ~ N(0, sigma_known_i^2 + r^2 sigma_i^2)   (independent).

* f absorbs everything that is smooth in x: the physics *and* any correlated
  part of the experimental error (they are indistinguishable from data alone).
* The independent scatter of the points around f is attributed to the
  uncorrelated part of the error. Its size, as a fraction r of the published
  error bars, is what we infer.
* sigma_known (optional) is uncorrelated noise you already know, such as
  statistical errors published separately, or rounding of the printed values.
  In that case r measures the uncorrelated fraction of the remaining
  (systematic) error.

r is estimated by profiling the GP marginal likelihood over the kernel
hyperparameters (amplitude A, length L); the polynomial mean is marginalized
analytically with a broad Gaussian prior.

The implied covariance of the published errors is

    Sigma = D [ (1 - r^2) rho + r^2 I ] D + diag(sigma_known^2),   D = diag(sigma),

where the correlation shape rho is *not* identifiable from the data (see
``gpcorr.covariance``).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .kernels import get_kernel, polynomial_basis

__all__ = ["infer_r", "RHatResult", "TRANSFORMS"]

TRANSFORMS = {
    "identity": lambda x: np.asarray(x, float),
    "sqrt": lambda x: np.sqrt(np.asarray(x, float)),
    "log": lambda x: np.log(np.asarray(x, float)),
}

_MEAN_PRIOR_SD = 10.0     # prior sd of the polynomial-mean coefficients, in standardized y units
_JITTER = 1e-10


# ----------------------------------------------------------------------------
# internal: the likelihood for one data set, in scaled units
# ----------------------------------------------------------------------------
class _Problem:
    """Holds the scaled data and evaluates the GP marginal likelihood."""

    def __init__(self, u, ys, s_free, s_known, kernel, mean_degree, min_length, max_length):
        self.u, self.ys, self.s_free, self.s_known = u, ys, s_free, s_known
        self.kname = kernel
        self.kern = get_kernel(kernel)
        H = polynomial_basis(u, mean_degree)
        self.Kmean = _MEAN_PRIOR_SD ** 2 * H @ H.T
        self.min_length, self.max_length = min_length, max_length
        self.bounds = [(np.log(1e-4), np.log(10.0)), (np.log(min_length), np.log(max_length))]
        self.n = len(u)
        self._deg = mean_degree

    def cov_signal(self, logA, logL, u1=None, u2=None):
        u1 = self.u if u1 is None else u1
        u2 = self.u if u2 is None else u2
        H1 = polynomial_basis(u1, self._deg)
        H2 = polynomial_basis(u2, self._deg)
        return _MEAN_PRIOR_SD ** 2 * H1 @ H2.T + self.kern(u1, u2, np.exp(logA), np.exp(logL))

    def noise_var(self, r):
        return self.s_known ** 2 + r ** 2 * self.s_free ** 2

    def nll(self, logA, logL, r):
        """Negative log marginal likelihood (up to a constant)."""
        K = self.Kmean + self.kern(self.u, self.u, np.exp(logA), np.exp(logL))
        K[np.diag_indices_from(K)] += self.noise_var(r) + _JITTER
        try:
            cf = cho_factor(K, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e12
        alpha = cho_solve(cf, self.ys, check_finite=False)
        return 0.5 * self.ys @ alpha + np.log(np.diag(cf[0])).sum() + 0.5 * self.n * np.log(2 * np.pi)

    def _starts(self, warm=None):
        Lmin = self.min_length
        starts = [(np.log(0.3), np.log(max(2 * Lmin, 0.15))), (np.log(1.0), np.log(max(Lmin * 1.05, 0.5))),
                  (np.log(0.05), np.log(max(2 * Lmin, 0.3)))]
        if warm is not None:
            starts.insert(0, tuple(warm))
        return starts

    def fit_hyper(self, r, warm=None):
        """Maximize the likelihood over (log A, log L) at fixed r. Returns (nll, logA, logL)."""
        best = None
        for s in self._starts(warm):
            s = [np.clip(s[k], *self.bounds[k]) for k in range(2)]
            res = minimize(lambda q: self.nll(q[0], q[1], r), s, method="L-BFGS-B", bounds=self.bounds)
            if best is None or res.fun < best.fun:
                best = res
        return float(best.fun), float(best.x[0]), float(best.x[1])

    def fit_free(self, r_max=1.5):
        """Joint maximum-likelihood fit of (log A, log L, r); faster, used in closure tests."""
        best = None
        for s in self._starts():
            for r0 in (0.1, 0.5):
                res = minimize(lambda q: self.nll(q[0], q[1], q[2]), [s[0], s[1], r0], method="L-BFGS-B",
                               bounds=self.bounds + [(1e-3, r_max)])
                if best is None or res.fun < best.fun:
                    best = res
        return float(best.x[2])


# ----------------------------------------------------------------------------
# result object
# ----------------------------------------------------------------------------
@dataclass
class RHatResult:
    """Outcome of :func:`infer_r`.

    Attributes
    ----------
    rhat : float
        Maximum-likelihood uncorrelated fraction (in units of the error bars).
    interval68, interval95 : (float, float)
        Profile-likelihood intervals (2 Delta lnL = 1 and 3.84).
    open68, open95 : (bool, bool)
        True where the interval reached the edge of the scanned r range.
    amplitude, length_scale : float
        Best-fit kernel amplitude (standardized y units) and length scale
        (fraction of the transformed x range).
    lnL_max : float
        Maximum log marginal likelihood.
    profile_r, profile_dlnL : ndarray
        The profile likelihood curve, lnL(r) - lnL_max.
    """

    rhat: float
    interval68: tuple
    interval95: tuple
    open68: tuple
    open95: tuple
    amplitude: float
    length_scale: float
    lnL_max: float
    profile_r: np.ndarray
    profile_dlnL: np.ndarray
    x: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    sigma_known: np.ndarray | None
    kernel: str
    x_transform: str
    log_y: bool
    min_length: float
    length_at_lower_bound: bool
    _prob: _Problem = field(repr=False)
    _center: float = field(repr=False)
    _scale: float = field(repr=False)
    _xlim: tuple = field(repr=False)

    # ---- convenience -----------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.x)

    @property
    def u(self) -> np.ndarray:
        """Scaled abscissa in [0, 1] (after x_transform)."""
        return self._prob.u

    @property
    def correlated_variance_fraction(self) -> float:
        """1 - min(rhat,1)^2: share of the (free) published variance that behaves as correlated."""
        return 1.0 - min(self.rhat, 1.0) ** 2

    def to_u(self, x):
        t = TRANSFORMS[self.x_transform](x)
        return (t - self._xlim[0]) / (self._xlim[1] - self._xlim[0])

    def delta_lnL(self, r0: float) -> float:
        """lnL(rhat) - lnL(r0), each maximized over the kernel hyperparameters.

        2*delta_lnL(r0) is approximately chi^2(1) distributed if r = r0 is true.
        Useful nulls: r0 = 1 (published errors fully uncorrelated) when no
        sigma_known is given; r0 = 0 (nothing beyond sigma_known) otherwise.
        """
        nll, _, _ = self._prob.fit_hyper(r0)
        return float(self.lnL_max + nll)

    def smooth(self, x_new=None, return_std=False):
        """GP prediction of the smooth component f at x_new (default: the data x).

        Returned in the units of y (exponentiated back if ``log_y``)."""
        p = self._prob
        u_new = self.u if x_new is None else self.to_u(np.asarray(x_new, float))
        la, ll = np.log(self.amplitude), np.log(self.length_scale)
        K = p.cov_signal(la, ll)
        K[np.diag_indices_from(K)] += p.noise_var(min(self.rhat, 10.0)) + _JITTER
        cf = cho_factor(K, lower=True)
        Ks = p.cov_signal(la, ll, u_new, p.u)
        mean_s = Ks @ cho_solve(cf, p.ys)
        out = mean_s * self._scale + self._center
        sd = None
        if return_std:
            Kss = p.cov_signal(la, ll, u_new, u_new)
            var = np.clip(np.diag(Kss) - np.einsum("ij,ji->i", Ks, cho_solve(cf, Ks.T)), 0, None)
            sd = np.sqrt(var) * self._scale
        if self.log_y:
            if sd is not None:
                sd = np.exp(out) * sd
            out = np.exp(out)
        return (out, sd) if return_std else out

    def pulls(self):
        """(y - f(x)) / sigma: should scatter with standard deviation ~ rhat."""
        return (self.y - self.smooth()) / self.sigma

    def covariance(self, shape="rbf", length=0.5, r=None):
        """Covariance matrix of the published errors implied by the fit.

        Parameters
        ----------
        shape : {"rbf", "full", "exp"} or ndarray
            Correlation shape of the correlated part (not identifiable from the
            data; use several to bracket the systematic uncertainty).
        length : float
            Correlation length for "rbf"/"exp", as a fraction of the
            (transformed) x range.
        r : float, optional
            Override the uncorrelated fraction (default ``min(rhat, 1)``).
        """
        from .covariance import build_covariance
        r = min(self.rhat, 1.0) if r is None else r
        return build_covariance(self.sigma, r, shape=shape, u=self.u, length=length, sigma_known=self.sigma_known)

    def summary(self) -> str:
        lo, hi = self.interval68
        lo95, hi95 = self.interval95
        what = "systematic error (beyond sigma_known)" if self.sigma_known is not None else "published error"
        lines = [
            f"gpcorr fit: n = {self.n} points, kernel = {self.kernel}, x_transform = {self.x_transform}"
            + (", log(y)" if self.log_y else ""),
            f"  r_hat = {self.rhat:.3f}   68% CI [{lo:.3f}, {hi:.3f}]{' (open)' if any(self.open68) else ''}"
            f"   95% CI [{lo95:.3f}, {hi95:.3f}]{' (open)' if any(self.open95) else ''}",
            f"  -> the points scatter by ~{100 * self.rhat:.0f}% of the {what};",
            f"     ~{100 * self.correlated_variance_fraction:.0f}% of that variance behaves as correlated.",
            f"  kernel length scale = {self.length_scale:.3f} of the x range (lower bound {self.min_length:.3f})",
        ]
        if self.sigma_known is None:
            lines.append(f"  2*DeltalnL vs r = 1 (fully uncorrelated errors): {2 * self.delta_lnL(1.0):.1f}")
        else:
            lines.append(f"  2*DeltalnL vs r = 0 (nothing beyond sigma_known): {2 * self.delta_lnL(0.0):.1f}")
        for w in self.warnings():
            lines.append("  WARNING: " + w)
        lines.append("  Note: correlated errors varying as fast as the point spacing look like noise and bias r_hat "
                     "upward; calibrate with gpcorr.calibrate().")
        return "\n".join(lines)

    def warnings(self):
        w = []
        if self.n < 8:
            w.append(f"only {self.n} points: r is weakly constrained.")
        if self.rhat > 1.0:
            w.append("r_hat > 1: the scatter exceeds the error bars. Either the errors are underestimated, or the "
                     "smooth model cannot follow the data (try x_transform='sqrt'/'log', log_y=True, or another kernel).")
        if self.length_at_lower_bound:
            w.append("the kernel length scale sits at its lower bound: the GP may be absorbing point-to-point noise "
                     "(r_hat biased low) or the data have structure on the scale of the bin spacing.")
        return w

    def __str__(self):
        return self.summary()

    def plot(self, **kw):
        from .plotting import plot_result
        return plot_result(self, **kw)


# ----------------------------------------------------------------------------
# public entry point
# ----------------------------------------------------------------------------
def infer_r(x, y, sigma, *, sigma_known=None, kernel="rbf", mean_degree=1, x_transform="identity",
            log_y=False, min_length=None, max_length=10.0, r_grid=None) -> RHatResult:
    """Infer the uncorrelated fraction r of the experimental errors of one data set.

    Parameters
    ----------
    x : array_like
        Smooth variable (centrality, multiplicity, pT, ...). Need not be sorted.
    y : array_like
        Measured values.
    sigma : array_like
        Published errors whose correlation is unknown (total errors, or the
        systematic errors if ``sigma_known`` is given). Symmetric; average
        asymmetric errors beforehand.
    sigma_known : array_like, optional
        Uncorrelated noise already known (separately published statistical
        errors, rounding of printed values, ...). Added in quadrature.
    kernel : {"rbf", "matern52", "matern32"}
        Kernel of the smooth component. Compare at least two.
    mean_degree : int
        Degree of the polynomial mean, marginalized analytically (default 1).
    x_transform : {"identity", "sqrt", "log"}
        Transformation of x before fitting. Choose the variable in which the
        observable is smoothest (e.g. sqrt(centrality) for flow harmonics).
    log_y : bool
        Fit ln(y) with errors sigma/y (for positive observables spanning
        orders of magnitude, e.g. multiplicities).
    min_length : float, optional
        Smallest kernel length scale, as a fraction of the transformed x range.
        Default 1.5 x the median spacing of the points: the GP is not allowed to
        wiggle between neighbouring points, otherwise it could absorb the noise.
    max_length : float
        Largest kernel length scale (fraction of the range).
    r_grid : array_like, optional
        Values of r for the profile (default 75 points in [0.01, 1.5]).

    Returns
    -------
    RHatResult
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    sigma = np.asarray(sigma, float)
    if not (x.shape == y.shape == sigma.shape) or x.ndim != 1:
        raise ValueError("x, y and sigma must be 1-d arrays of the same length")
    if len(x) < 4:
        raise ValueError("need at least 4 points")
    if np.any(sigma < 0) or not np.all(np.isfinite(np.r_[x, y, sigma])):
        raise ValueError("sigma must be >= 0 and all inputs finite")
    sk = None if sigma_known is None else np.asarray(sigma_known, float)
    if sk is not None and sk.shape != x.shape:
        raise ValueError("sigma_known must have the same length as x")
    if x_transform not in TRANSFORMS:
        raise ValueError(f"x_transform must be one of {sorted(TRANSFORMS)}")

    # ---- scaling ------------------------------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        t = TRANSFORMS[x_transform](x)
    if not np.all(np.isfinite(t)):
        raise ValueError(f"x_transform={x_transform!r} produced non-finite values (check x > 0)")
    xlim = (t.min(), t.max())
    if xlim[1] == xlim[0]:
        raise ValueError("x must take at least two distinct values")
    u = (t - xlim[0]) / (xlim[1] - xlim[0])
    if log_y:
        if np.any(y <= 0):
            raise ValueError("log_y requires y > 0")
        yt, s_free, s_kn = np.log(y), sigma / y, (None if sk is None else sk / y)
    else:
        yt, s_free, s_kn = y, sigma, sk
    center = float(np.mean(yt))
    scale = float(np.std(yt)) or float(np.median(s_free)) or 1.0
    ys = (yt - center) / scale
    s_free_s = s_free / scale
    s_known_s = np.zeros_like(ys) if s_kn is None else s_kn / scale

    if min_length is None:
        du = np.diff(np.sort(np.unique(u)))
        min_length = 1.5 * float(np.median(du))
    prob = _Problem(u, ys, s_free_s, s_known_s, kernel, mean_degree, min_length, max_length)

    # ---- profile likelihood in r ------------------------------------------
    rg = np.linspace(0.01, 1.5, 75) if r_grid is None else np.sort(np.asarray(r_grid, float))
    if sk is not None:
        rg = np.unique(np.r_[0.0, rg])
    prof, pars, warm = [], [], None
    for r in rg:
        nll, la, ll = prob.fit_hyper(r, warm)
        warm = (la, ll)
        prof.append(-nll)
        pars.append((la, ll))
    prof = np.array(prof)
    i = int(np.argmax(prof))
    fine = np.linspace(rg[max(i - 1, 0)], rg[min(i + 1, len(rg) - 1)], 21)
    pf, pp = [], []
    for r in fine:
        nll, la, ll = prob.fit_hyper(r, pars[i])
        pf.append(-nll)
        pp.append((la, ll))
    pf = np.array(pf)
    j = int(np.argmax(pf))
    if pf[j] >= prof[i]:
        rhat, lnL_max, (la, ll) = float(fine[j]), float(pf[j]), pp[j]
    else:
        rhat, lnL_max, (la, ll) = float(rg[i]), float(prof[i]), pars[i]
    allr = np.r_[rg, fine]
    allp = np.r_[prof, pf]
    o = np.argsort(allr)
    allr, allp = allr[o], np.minimum(allp[o] - lnL_max, 0.0)

    def interval(level):
        lo = _crossing(allr, allp, rhat, -level, side=-1)
        hi = _crossing(allr, allp, rhat, -level, side=+1)
        return (lo[0], hi[0]), (lo[1], hi[1])

    i68, o68 = interval(0.5)
    i95, o95 = interval(1.92)
    res = RHatResult(rhat=rhat, interval68=i68, interval95=i95, open68=o68, open95=o95,
                     amplitude=float(np.exp(la)), length_scale=float(np.exp(ll)), lnL_max=lnL_max,
                     profile_r=allr, profile_dlnL=allp, x=x, y=y, sigma=sigma, sigma_known=sk,
                     kernel=kernel, x_transform=x_transform, log_y=log_y, min_length=float(min_length),
                     length_at_lower_bound=bool(np.exp(ll) < 1.02 * min_length),
                     _prob=prob, _center=center, _scale=scale, _xlim=xlim)
    for w in res.warnings():
        warnings.warn(w, stacklevel=2)
    return res


def _crossing(r, p, rhat, level, side):
    """Where the profile p(r) first drops below `level` moving away from rhat."""
    k0 = int(np.argmin(np.abs(r - rhat)))
    idx = range(k0, -1, -1) if side < 0 else range(k0, len(r))
    prev = k0
    for k in idx:
        if p[k] < level:
            # linear interpolation between prev (above) and k (below)
            r1, r2, p1, p2 = r[prev], r[k], p[prev], p[k]
            return float(r1 + (level - p1) * (r2 - r1) / (p2 - p1)) if p2 != p1 else float(r2), False
        prev = k
    return float(r[0] if side < 0 else r[-1]), True

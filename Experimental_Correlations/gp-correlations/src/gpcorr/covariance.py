"""Build experimental covariance matrices from an inferred uncorrelated fraction.

For one data set with published errors sigma_i,

    Sigma = D [ (1 - r^2) rho + r^2 I ] D + diag(sigma_known^2),   D = diag(sigma).

The data constrain r but NOT the correlation shape rho of the correlated part
(a smooth correlated shift is indistinguishable from physics). Always bracket
the shape, e.g. ``"full"`` (pure normalization) and ``"rbf"`` with a few
lengths, and propagate the spread as a systematic uncertainty:
see :func:`covariance_variants`.
"""
from __future__ import annotations

import warnings

import numpy as np

__all__ = ["correlation_matrix", "build_covariance", "block_covariance", "covariance_variants"]


def correlation_matrix(u, shape="rbf", length=0.5):
    """Correlation matrix of the correlated error component.

    Parameters
    ----------
    u : array_like
        Positions of the points, ideally scaled to [0, 1] (``RHatResult.u``).
    shape : {"full", "rbf", "exp", "none"} or ndarray
        "full": rho_ij = 1 (100% correlated; a normalization uncertainty).
        "rbf":  rho_ij = exp(-(u_i - u_j)^2 / (2 length^2)).
        "exp":  rho_ij = exp(-|u_i - u_j| / length).
        "none": identity (the correlated part is in fact independent).
        An explicit (n, n) matrix is used as given.
    length : float
        Correlation length for "rbf"/"exp" in units of u.
    """
    u = np.asarray(u, float)
    n = len(u)
    if isinstance(shape, np.ndarray):
        if shape.shape != (n, n):
            raise ValueError("explicit correlation matrix has the wrong shape")
        return shape
    d = np.subtract.outer(u, u)
    if shape == "full":
        return np.ones((n, n))
    if shape == "rbf":
        return np.exp(-0.5 * (d / length) ** 2)
    if shape == "exp":
        return np.exp(-np.abs(d) / length)
    if shape == "none":
        return np.eye(n)
    raise ValueError(f"unknown shape {shape!r}")


def build_covariance(sigma, r, shape="rbf", u=None, length=0.5, sigma_known=None):
    """Sigma = D[(1-r^2) rho + r^2 I]D + diag(sigma_known^2).

    ``r`` is clipped to [0, 1] (r > 1 means the errors look underestimated; the
    covariance is then built from the published errors as fully uncorrelated).
    ``u`` is required for "rbf"/"exp" shapes; if omitted, equally spaced points
    in [0, 1] are assumed.
    """
    sigma = np.asarray(sigma, float)
    n = len(sigma)
    if r > 1:
        warnings.warn("r > 1 clipped to 1 when building the covariance", stacklevel=2)
    r = float(np.clip(r, 0.0, 1.0))
    u = np.linspace(0, 1, n) if u is None else np.asarray(u, float)
    rho = correlation_matrix(u, shape, length)
    C = np.outer(sigma, sigma) * ((1 - r ** 2) * rho + r ** 2 * np.eye(n))
    if sigma_known is not None:
        C = C + np.diag(np.asarray(sigma_known, float) ** 2)
    return C


def block_covariance(blocks, cross=None):
    """Covariance of several data sets (observables) stacked into one vector.

    Parameters
    ----------
    blocks : list of dict
        Each with keys ``sigma``, ``r`` and optionally ``shape``, ``u``,
        ``length``, ``sigma_known`` (as in :func:`build_covariance`), or an
        :class:`~gpcorr.RHatResult` (its fitted values are used, with
        ``shape="rbf", length=0.5``).
    cross : (m, m) array_like, optional
        Correlation coefficients between the *correlated parts* of different
        blocks (e.g. 0.8 for yields of different species sharing a
        centrality-determination systematic). Diagonal ignored. Default: 0.
        Cross blocks use rho_cross = c_ab * correlation in u between the two
        grids (same shape/length as block a).
    """
    from .core import RHatResult
    spec = []
    for b in blocks:
        if isinstance(b, RHatResult):
            b = dict(sigma=b.sigma, r=min(b.rhat, 1.0), u=b.u, sigma_known=b.sigma_known)
        b = dict(b)
        b.setdefault("shape", "rbf")
        b.setdefault("length", 0.5)
        b["sigma"] = np.asarray(b["sigma"], float)
        b.setdefault("u", np.linspace(0, 1, len(b["sigma"])))
        b["r"] = float(np.clip(b["r"], 0, 1))
        spec.append(b)
    m = len(spec)
    cross = np.zeros((m, m)) if cross is None else np.asarray(cross, float)
    sizes = [len(b["sigma"]) for b in spec]
    off = np.r_[0, np.cumsum(sizes)]
    C = np.zeros((off[-1], off[-1]))
    for a, A in enumerate(spec):
        sa = slice(off[a], off[a + 1])
        C[sa, sa] = build_covariance(A["sigma"], A["r"], A["shape"], A["u"], A["length"], A.get("sigma_known"))
        for b in range(a + 1, m):
            if cross[a, b] == 0:
                continue
            B = spec[b]
            sb = slice(off[b], off[b + 1])
            d = np.subtract.outer(np.asarray(A["u"]), np.asarray(B["u"]))
            if A["shape"] == "full":
                rho = np.ones_like(d)
            elif A["shape"] == "exp":
                rho = np.exp(-np.abs(d) / A["length"])
            else:
                rho = np.exp(-0.5 * (d / A["length"]) ** 2)
            ca = A["sigma"] * np.sqrt(1 - A["r"] ** 2)
            cb = B["sigma"] * np.sqrt(1 - B["r"] ** 2)
            C[sa, sb] = cross[a, b] * np.outer(ca, cb) * rho
            C[sb, sa] = C[sa, sb].T
    ev = np.linalg.eigvalsh(C)
    if ev.min() < -1e-10 * ev.max():
        warnings.warn("block covariance is not positive semi-definite: reduce the cross correlations",
                      stacklevel=2)
    return C


def covariance_variants(result, lengths=(0.2, 0.5, 1.0), include_full=True, include_diag=True):
    """Dictionary of covariance matrices bracketing the unknown correlation shape.

    Run your downstream analysis with each and quote the spread as a
    systematic uncertainty. Keys: "diag" (published errors, independent),
    "full", "rbf_<length>".
    """
    out = {}
    if include_diag:
        s2 = result.sigma ** 2 + (0 if result.sigma_known is None else result.sigma_known ** 2)
        out["diag"] = np.diag(s2)
    if include_full:
        out["full"] = result.covariance("full")
    for L in lengths:
        out[f"rbf_{L:g}"] = result.covariance("rbf", length=L)
    return out

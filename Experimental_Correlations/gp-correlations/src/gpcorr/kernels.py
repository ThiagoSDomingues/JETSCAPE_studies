"""Covariance kernels for the smooth (physics + correlated error) component.

All kernels act on the *scaled* abscissa u in [0, 1] (see ``gpcorr.core``),
so length scales are dimensionless fractions of the data range.
"""
from __future__ import annotations

import numpy as np


def rbf(u1, u2, amplitude, length):
    """Squared-exponential kernel  A^2 exp(-d^2 / (2 L^2)). Infinitely smooth."""
    d = np.subtract.outer(u1, u2)
    return amplitude ** 2 * np.exp(-0.5 * (d / length) ** 2)


def matern52(u1, u2, amplitude, length):
    """Matern-5/2 kernel: twice differentiable, less smooth than the RBF."""
    d = np.abs(np.subtract.outer(u1, u2)) * np.sqrt(5.0) / length
    return amplitude ** 2 * (1.0 + d + d ** 2 / 3.0) * np.exp(-d)


def matern32(u1, u2, amplitude, length):
    """Matern-3/2 kernel: once differentiable, the roughest kernel offered."""
    d = np.abs(np.subtract.outer(u1, u2)) * np.sqrt(3.0) / length
    return amplitude ** 2 * (1.0 + d) * np.exp(-d)


KERNELS = {"rbf": rbf, "matern52": matern52, "matern32": matern32}


def polynomial_basis(u, degree):
    """Columns 1, (u-1/2), (u-1/2)^2, ... used for the GP mean (marginalized)."""
    if degree < 0:
        return np.zeros((len(u), 0))
    c = np.asarray(u) - 0.5
    return np.vstack([c ** k for k in range(degree + 1)]).T


def get_kernel(name):
    try:
        return KERNELS[name]
    except KeyError:
        raise ValueError(f"unknown kernel {name!r}; choose one of {sorted(KERNELS)}") from None

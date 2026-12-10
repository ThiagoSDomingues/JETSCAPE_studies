"""Diagnostic plots (matplotlib is imported lazily)."""
from __future__ import annotations

import numpy as np

DATA = "#257de0"
FIT = "#f47230"
GREY = "#6b6b6b"


def _plt():
    import matplotlib.pyplot as plt
    return plt


def plot_result(res, axes=None, xlabel="x", ylabel="y", title=None):
    """Three panels: data + smooth GP fit, pulls, profile likelihood of r.

    In the first panel the thin error bars are the published errors and the
    thick inner bars are the uncorrelated part r_hat * sigma inferred by the fit.
    """
    plt = _plt()
    if axes is None:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    else:
        fig = axes[0].figure
    a0, a1, a2 = axes
    o = np.argsort(res.x)
    xs = np.linspace(res.x.min(), res.x.max(), 300)
    m, sd = res.smooth(xs, return_std=True)
    a0.fill_between(xs, m - sd, m + sd, color=FIT, alpha=0.25, lw=0)
    a0.plot(xs, m, color=FIT, lw=1.8, label="smooth GP component")
    a0.errorbar(res.x, res.y, res.sigma, fmt="none", ecolor=DATA, alpha=0.45, lw=1, capsize=2,
                label="published error")
    r = min(res.rhat, 1.5)
    a0.errorbar(res.x, res.y, r * res.sigma, fmt="o", ms=3.5, color=DATA, ecolor=DATA, lw=2.5,
                label=fr"uncorrelated part ($\hat r\,\sigma$)")
    a0.set_xlabel(xlabel)
    a0.set_ylabel(ylabel)
    a0.legend(frameon=False, fontsize=8)

    p = res.pulls()
    a1.axhspan(-res.rhat, res.rhat, color=FIT, alpha=0.2, lw=0, label=fr"$\pm\hat r$ = $\pm${res.rhat:.2f}")
    a1.axhline(0, color=GREY, lw=0.8)
    for s in (-1, 1):
        a1.axhline(s, color=GREY, lw=0.8, ls=":")
    a1.plot(res.x[o], p[o], "o", color=DATA, ms=4)
    a1.set_xlabel(xlabel)
    a1.set_ylabel(r"pull $(y-f)/\sigma$")
    a1.set_ylim(-max(1.3, 1.2 * np.abs(p).max()), max(1.3, 1.2 * np.abs(p).max()))
    a1.legend(frameon=False, fontsize=8, loc="upper right")
    a1.set_title("dotted: published error bars", fontsize=8.5, color=GREY)

    a2.plot(res.profile_r, 2 * res.profile_dlnL, color=FIT, lw=1.8)
    a2.axhline(-1, color=GREY, lw=0.8, ls="--")
    a2.axhline(-3.84, color=GREY, lw=0.8, ls=":")
    a2.axvline(res.rhat, color=DATA, lw=1)
    lo, hi = res.interval68
    a2.axvspan(lo, hi, color=DATA, alpha=0.12, lw=0)
    a2.set_ylim(-10, 0.5)
    a2.set_xlim(0, res.profile_r.max())
    a2.set_xlabel(r"uncorrelated fraction $r$")
    a2.set_ylabel(r"$2\,\Delta\ln L$")
    a2.text(0.97, 0.06, fr"$\hat r$ = {res.rhat:.2f} [{lo:.2f}, {hi:.2f}]", transform=a2.transAxes, ha="right",
            fontsize=9)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_calibration(cal, ax=None):
    """r_hat (median and 68% band of closure tests) versus true r, with the observed value."""
    plt = _plt()
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
    else:
        fig = ax.figure
    cols = [FIT, "#00a37a", "#8e6bd6", GREY]
    for c, s in zip(cols, cal.shapes):
        q = cal.quantiles[s]
        ax.fill_between(cal.r_true, q[:, 0], q[:, 2], color=c, alpha=0.2, lw=0)
        ax.plot(cal.r_true, q[:, 1], "o-", color=c, ms=3.5, label=f"correlated shape: {s}")
    lim = max(cal.r_true.max(), cal.observed) * 1.05
    ax.plot([0, lim], [0, lim], color=GREY, lw=0.8, ls="--", label="perfect recovery")
    ax.axhline(cal.observed, color=DATA, lw=1.5, label=fr"observed $\hat r$ = {cal.observed:.2f}")
    ax.set_xlabel("true r")
    ax.set_ylabel(r"recovered $\hat r$ (median, 68%)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig

"""Figures used in README.md (written to docs/img/)."""
import pathlib
import warnings

import matplotlib.pyplot as plt
import numpy as np

import gpcorr

warnings.simplefilter("ignore")
OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

x = np.linspace(2.5, 72.5, 20)
u = (x - x.min()) / np.ptp(x)
truth = 1600 * np.exp(-x / 22) + 40
sigma = 0.06 * truth

# ---- concept: same error bars, different correlations -----------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, r, seed, title in ((axes[0], 1.0, 3, "uncorrelated errors ($r = 1$)\npoints scatter by about one error bar"),
                           (axes[1], 0.15, 5, "mostly correlated errors ($r = 0.15$)\npoints shift together and stay smooth")):
    y = gpcorr.simulate(truth, sigma, r, shape="rbf", u=u, length=0.5, rng=seed)
    ax.plot(x, truth / truth, "k--", lw=1, label="truth")
    ax.errorbar(x, y / truth, sigma / truth, fmt="o", ms=4, capsize=2, color="#257de0", label="data / truth")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x (e.g. centrality)")
axes[0].set_ylabel("data / truth")
axes[0].legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "concept.png", dpi=160)

# ---- quickstart fit -----------------------------------------------------------
y = gpcorr.simulate(truth, sigma, 0.3, shape="rbf", u=u, length=0.5, rng=np.random.default_rng(42))
res = gpcorr.infer_r(x, y, sigma, log_y=True)
res.plot(xlabel="x", ylabel="y").savefig(OUT / "quickstart_fit.png", dpi=140, bbox_inches="tight")
print(res.summary())

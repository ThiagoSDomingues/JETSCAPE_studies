# %% [markdown]
# # Tutorial 5 — Using the inferred covariance in your analysis
#
# You have $\hat r$. Now what? This tutorial shows:
#
# 1. how to put the covariance into a fit;
# 2. **why the correlation shape matters**, with a coverage test where we know the truth;
# 3. how to bracket the unknown shape and quote a systematic uncertainty;
# 4. how to combine several observables;
# 5. lessons from applying the method to a full Bayesian calibration.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
import gpcorr

rng = np.random.default_rng(7)

# %% [markdown]
# ## 1. A measurement and a model
#
# Truth: $y = A\,e^{-x/\tau} + c$ with $A = 1600$, $\tau = 22$, $c = 40$, measured at 20 points with 6%
# errors. The true error covariance has $r = 0.25$ and an RBF correlation of length 0.5. In a real analysis
# you never know the length; here we know it, so we can check.

# %%
x = np.linspace(2.5, 72.5, 20)
u = (x - x.min()) / np.ptp(x)
model = lambda p, x: p[0] * np.exp(-x / p[1]) + p[2]
p_true = np.array([1600.0, 22.0, 40.0])
truth = model(p_true, x)
sigma = 0.06 * truth
S_true = gpcorr.build_covariance(sigma, 0.25, shape="rbf", u=u, length=0.5)

y = gpcorr.simulate(truth, sigma, 0.25, shape="rbf", u=u, length=0.5, rng=rng)
res = gpcorr.infer_r(x, y, sigma, log_y=True)
print(res.summary())

# %% [markdown]
# This single realization gives $\hat r \approx 0.17$, below the true 0.25. That is within the
# experiment-to-experiment spread (Tutorial 2); we use it as is, as you would in practice.
#
# ## 2. Fitting with a full covariance (generalized least squares)
#
# With a covariance $\Sigma = LL^{\mathsf T}$ (Cholesky decomposition), minimize $\chi^2 = |L^{-1}(m(p) - y)|^2$.
# Any least-squares routine works on the "whitened" residuals $L^{-1}(m - y)$.

# %%
def gls_fit(y, C, p0=p_true * 1.05):
    L = np.linalg.cholesky(C)
    fun = lambda p: np.linalg.solve(L, model(p, x) - y)
    r = least_squares(fun, p0)
    cov = np.linalg.inv(r.jac.T @ r.jac)
    return r.x, np.sqrt(np.diag(cov)), 2 * r.cost

variants = gpcorr.covariance_variants(res, lengths=(0.2, 0.5, 1.0))   # diag, full, rbf_0.2, rbf_0.5, rbf_1
variants["true covariance"] = S_true
print(f"{'covariance':16s} {'A':>14s} {'tau':>14s} {'c':>12s} {'chi2/ndf':>10s}")
for name, C in variants.items():
    p, s, chi2 = gls_fit(y, C)
    print(f"{name:16s} {p[0]:7.0f} ± {s[0]:4.0f} {p[1]:7.2f} ± {s[1]:4.2f} {p[2]:6.1f} ± {s[2]:4.1f} {chi2:6.1f}/{len(x) - 3}")

# %% [markdown]
# Already from one experiment:
#
# * **diag** (published errors treated as independent) gives $\chi^2/\mathrm{ndf} \approx 0.02$. The
#   points fit "too well", the classic sign of correlated errors treated as independent.
# * The covariances built from $\hat r$ give $\chi^2/\mathrm{ndf}$ near 1.
# * The quoted uncertainty on $\tau$ ranges from 0.3 to 1.7 depending on the assumed shape. Which one is right?

# %% [markdown]
# ## 3. Coverage test: which error bars can you trust?
#
# Repeat the experiment 300 times with the same true covariance, using the covariance built from the
# single $\hat r$ above. For each parameter compute the pull $(\hat p - p_{\rm true})/\sigma_p$. Honest error
# bars give pulls with standard deviation 1.

# %%
pulls = {k: [] for k in variants}
for _ in range(300):
    yy = gpcorr.simulate(truth, sigma, 0.25, shape="rbf", u=u, length=0.5, rng=rng)
    for k, C in variants.items():
        p, s, _ = gls_fit(yy, C)
        pulls[k].append((p - p_true) / s)

names = list(variants)
sd = np.array([np.std(pulls[k], axis=0) for k in names])
fig, ax = plt.subplots(figsize=(7.5, 3.6))
w = 0.26
for j, (par, col) in enumerate(zip(["A", r"$\tau$", "c"], ["#257de0", "#f47230", "#00a37a"])):
    ax.bar(np.arange(len(names)) + (j - 1) * w, sd[:, j], w, label=par, color=col)
ax.axhline(1, color="k", lw=1)
ax.set_xticks(range(len(names)), names, rotation=20)
ax.set_ylabel("std of pulls\n(1 = honest error bars)")
ax.set_yscale("log"); ax.set_yticks([0.5, 1, 2, 5], ["0.5", "1", "2", "5"])
ax.yaxis.set_minor_formatter(plt.NullFormatter())
ax.legend(frameon=False, ncol=3)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
for k, v in zip(names, sd):
    print(f"{k:16s} pull std  A {v[0]:.2f}   tau {v[1]:.2f}   c {v[2]:.2f}")

# %% [markdown]
# **This is the key result of the tutorial.**
#
# * **diag** underestimates the uncertainty on the normalization $A$ (pull width about 1.8): the
#   correlated part of the error moves every point together, which looks like a change of $A$.
# * **full** (100% correlated) is the most dangerous choice. It treats the correlated part as a pure
#   normalization, which leaves almost no room for shape distortions, so it is **overconfident on the shape
#   parameter $\tau$ by a factor of about 5**.
# * **rbf** with the right length is honest. A shorter length (0.2) is conservative and a longer one
#   (1.0) is overconfident.
#
# So inferring $r$ is necessary but not sufficient: the **shape** of the correlation controls the
# uncertainty on shape parameters, and the data cannot determine it.

# %% [markdown]
# ## 4. Bracketing the shape in practice
#
# Without access to the truth, a defensible recipe is:
#
# 1. use a **smooth, moderately short** correlation (e.g. `rbf` with length 0.2–0.5) as the baseline, which
#    errs on the conservative side;
# 2. repeat the analysis with the other variants;
# 3. quote the spread of central values as a systematic uncertainty.

# %%
cent = {k: gls_fit(y, C)[0][1] for k, C in variants.items() if k != "true covariance"}
base = gls_fit(y, variants["rbf_0.2"])
spread = max(cent.values()) - min(cent.values())
print(f"tau = {base[0][1]:.2f} ± {base[1][1]:.2f} (fit, rbf_0.2 baseline) ± {spread / 2:.2f} (covariance shape)")

# %% [markdown]
# Better still, ask the experiment: the breakdown of the systematic error into sources (normalization,
# efficiency, ...) fixes the shape, and `gpcorr` can then check the remaining uncorrelated fraction.

# %% [markdown]
# ## 5. Several observables at once
#
# Observables from the same experiment often share systematic sources (e.g. the centrality determination).
# `block_covariance` stacks several fits and lets you set correlation coefficients between their correlated
# parts. Here we use ALICE $dN_{\rm ch}/d\eta$ and $dE_T/d\eta$ from Tutorial 3, with an *assumed*
# cross-correlation of 0.8 for illustration.

# %%
import pandas as pd, warnings
et = pd.read_csv("../examples/data/alice_pbpb2760_dET_deta.csv", comment="#")
nch = pd.read_csv("../examples/data/alice_pbpb2760_dNch_deta.csv", comment="#")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    r_et = gpcorr.infer_r(et.cent_mid, et.value, et.err, x_transform="sqrt", log_y=True)
    r_nch = gpcorr.infer_r(nch.cent_mid, nch.value, nch.err, x_transform="sqrt", log_y=True)

# put both on a common scaled centrality axis so cross-correlations refer to the same centralities
u_common = lambda c: np.sqrt(c) / np.sqrt(72.5)
blocks = [dict(sigma=r_nch.sigma, r=min(r_nch.rhat, 1), u=u_common(nch.cent_mid.values), length=0.5),
          dict(sigma=r_et.sigma, r=min(r_et.rhat, 1), u=u_common(et.cent_mid.values), length=0.5)]
C = gpcorr.block_covariance(blocks, cross=[[1, 0.8], [0.8, 1]])
d = np.sqrt(np.diag(C))
plt.figure(figsize=(4.6, 4))
plt.imshow(C / np.outer(d, d), vmin=-1, vmax=1, cmap="RdBu_r")
plt.axhline(len(nch) - 0.5, color="k", lw=0.8); plt.axvline(len(nch) - 0.5, color="k", lw=0.8)
plt.title(r"$dN_{\rm ch}/d\eta$ (8) + $dE_T/d\eta$ (22)", fontsize=10)
plt.colorbar(label="correlation"); plt.xticks([]); plt.yticks([])
plt.show()

# %% [markdown]
# Cross-correlations between observables are **not** constrained by `gpcorr`: the method sees one data set
# at a time. Choose them from what you know about shared systematic sources, and vary them.
#
# ## 6. Lessons from a full Bayesian calibration
#
# We applied the method to the JETSCAPE calibration (arXiv:2011.01430), which uses 146 Pb–Pb and Au–Au data
# points to constrain $\eta/s$ and $\zeta/s$:
#
# * For yields and $\langle p_T\rangle$ the published errors behaved as 80–98% correlated
#   ($\hat r \approx 0.02$–$0.2$).
# * The data strongly preferred a correlated covariance ($\Delta\ln L_{\max} \approx +96$ over diagonal).
# * **But model uncertainties can mask the effect.** When the emulator's own uncertainty is larger than
#   the experimental *shape* uncertainty, a better experimental covariance changes the posteriors little.
#   Compare $\sigma_{\rm emulator}$ (or your model uncertainty) with $\hat r\,\sigma_{\rm exp}$ before
#   expecting large changes.
# * **Correlated errors can make a calibration over-constrained.** With fully correlated errors the only
#   freedom left in shape is $\hat r\,\sigma_i$, often below 1% of the value, which is smaller than any model's
#   accuracy. The fit then chases model artefacts. Always add a **model-discrepancy** term (or the emulator
#   covariance) to the likelihood when you use correlated experimental errors.
#
# ## Checklist for your analysis
#
# - [ ] Fit each observable separately; check the pulls and try two kernels and variables (Tutorial 3).
# - [ ] Calibrate $\hat r$ with closure tests (Tutorial 2).
# - [ ] Build several covariance shapes; use a smooth, moderately short correlation as the baseline.
# - [ ] Run your analysis with each; quote the spread.
# - [ ] Include model or emulator uncertainty in the likelihood.
# - [ ] If you can, ask the experiment for the breakdown of the systematic errors.

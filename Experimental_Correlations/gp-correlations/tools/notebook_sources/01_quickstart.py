# %% [markdown]
# # Tutorial 1 — Quick start: how much of an error bar is correlated?
#
# **The problem.** Experiments usually publish one error bar $\sigma_i$ per data point, but not how the
# errors of different points are correlated. In a fit or a Bayesian calibration you need the full covariance
# matrix $\Sigma_{ij}$, so the usual choice is to assume the errors are independent (a diagonal $\Sigma$).
# That can be badly wrong: most systematic uncertainties (normalization, efficiency, centrality
# determination, ...) shift *all* points together.
#
# **The idea.** Errors that are uncorrelated make the points scatter randomly around the true curve. Errors
# that are correlated shift the points *coherently*, so the points stay on a smooth curve, just a displaced
# one. If the published points scatter much less than their error bars, most of the error must be
# correlated. `gpcorr` measures this with a Gaussian process (GP):
#
# $$ y_i = f(x_i) + \epsilon_i, \qquad f \sim \mathcal{GP}, \qquad \epsilon_i \sim \mathcal N(0,\; r^2\sigma_i^2). $$
#
# * $f$ is a smooth function. It absorbs the physics **and** the correlated part of the error,
#   because the two cannot be told apart from the data alone.
# * $r$ is the **uncorrelated fraction**: the point-to-point scatter, in units of the error bars.
#   $r = 1$ means fully independent errors; $r \ll 1$ means mostly correlated errors.
#
# Once $r$ is known, the covariance of the published errors is
#
# $$ \Sigma = D\,[(1-r^2)\,\rho + r^2\,I]\,D, \qquad D = \mathrm{diag}(\sigma_i), $$
#
# where $\rho$ is the correlation shape of the correlated part.
#
# This tutorial runs the method on synthetic data where we know the right answer.

# %%
import numpy as np
import matplotlib.pyplot as plt
import gpcorr

rng = np.random.default_rng(42)

# %% [markdown]
# ## 1. A synthetic measurement with a known answer
#
# A falling curve measured at 20 centralities, with a 6% error bar on each point.
# We choose **r = 0.3**: only 9% of the variance ($r^2$) is point-to-point noise, and 91% is correlated,
# here through a smooth correlation with length 0.5 of the x range.

# %%
x = np.linspace(2.5, 72.5, 20)                 # e.g. centrality bins (%)
truth = 1600 * np.exp(-x / 22) + 40            # the "physics"
sigma = 0.06 * truth                           # published error bars
r_true = 0.3

y = gpcorr.simulate(truth, sigma, r_true, shape="rbf", u=(x - x.min()) / np.ptp(x), length=0.5, rng=rng)

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(x, truth, "k--", lw=1, label="truth")
ax.errorbar(x, y, sigma, fmt="o", ms=4, capsize=2, label="measurement (published error bars)")
ax.set_xlabel("centrality (%)"); ax.set_ylabel("y"); ax.legend(frameon=False)
ax.set_yscale("log")
plt.show()

# %% [markdown]
# Look at the plot: the points all sit on the *same side* of the truth over long stretches, and they
# scatter around a smooth curve much less than their error bars. That is the signature of correlated errors.

# %% [markdown]
# ## 2. Infer the uncorrelated fraction
#
# One call does it. `log_y=True` (fit $\ln y$ with relative errors) is optional; it makes this curve,
# which spans more than an order of magnitude, easier for the GP to follow. Tutorial 3 explains how to choose
# this and the other options.

# %%
res = gpcorr.infer_r(x, y, sigma, log_y=True)
print(res.summary())

# %% [markdown]
# The estimate is consistent with the true value $r = 0.3$. The summary also reports:
#
# * a **68% and 95% interval** from the profile likelihood (the likelihood maximized over the GP
#   hyperparameters at each fixed $r$);
# * **$2\Delta\ln L$ against $r = 1$**: how strongly the data reject the usual assumption of independent
#   errors (a value of 4 is about 2σ, 9 about 3σ);
# * a reminder that correlated errors varying as fast as the point spacing would look like noise and bias
#   $\hat r$ upward (Tutorial 2 shows how to check this).

# %% [markdown]
# ## 3. Look at the diagnostics

# %%
fig = res.plot(xlabel="centrality (%)", ylabel="y")
plt.show()

# %% [markdown]
# * **Left:** the smooth GP component (orange) and the data. The thin bars are the published errors; the
#   thick bars are the uncorrelated part $\hat r\,\sigma_i$ the fit attributes to point-to-point noise.
# * **Middle:** pulls $(y_i - f(x_i))/\sigma_i$. They scatter by about $\pm\hat r$ (shaded), not $\pm 1$
#   (dotted lines). If the pulls showed a clear pattern, the smooth model would be failing to describe
#   the data.
# * **Right:** the profile likelihood of $r$. The dashed line at $2\Delta\ln L = -1$ gives the 68%
#   interval, the dotted line at $-3.84$ the 95% interval.

# %% [markdown]
# ## 4. Build the covariance matrix for your analysis
#
# The data tell us $r$, but **not** the shape $\rho$ of the correlated part. A smooth correlated shift looks
# exactly like physics. So build several plausible shapes and use the spread of your final results as a
# systematic uncertainty (Tutorial 5 does this in a real fit).

# %%
variants = gpcorr.covariance_variants(res, lengths=(0.2, 0.5, 1.0))
fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
for ax, (name, C) in zip(axes, [(k, variants[k]) for k in ("diag", "rbf_0.2", "rbf_0.5", "full")]):
    d = np.sqrt(np.diag(C))
    im = ax.imshow(C / np.outer(d, d), vmin=0, vmax=1, cmap="viridis")
    ax.set_title(name); ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=axes, shrink=0.8, label="correlation")
plt.show()

# %% [markdown]
# `res.covariance(shape, length)` returns a single matrix. Its diagonal is always $\sigma_i^2$: the published
# error bars are kept, and only their correlations are added.

# %%
Sigma = res.covariance(shape="rbf", length=0.5)
print("diagonal reproduces the published errors:", np.allclose(np.sqrt(np.diag(Sigma)), sigma))

# %% [markdown]
# ## Summary
#
# ```python
# res = gpcorr.infer_r(x, y, sigma)        # infer r
# print(res.summary()); res.plot()         # read it, check it
# Sigma = res.covariance("rbf")            # use it
# ```
#
# **Next:** [Tutorial 2](02_closure_tests.ipynb) shows how far to trust $\hat r$, and how to calibrate it with
# closure tests.

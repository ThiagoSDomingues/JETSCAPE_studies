# %% [markdown]
# # Tutorial 2 — Closure tests: how far can you trust $\hat r$?
#
# The GP's smooth component $f$ absorbs anything smooth in $x$. Two consequences follow:
#
# * correlated errors that vary **slowly** with $x$ are absorbed into $f$ and correctly counted as
#   correlated, so $\hat r$ is close to the truth;
# * correlated errors that vary **as fast as the point spacing** look exactly like noise, so they are counted
#   as uncorrelated and $\hat r$ is **biased upward**.
#
# On top of that, with few points $\hat r$ fluctuates and is slightly biased low (the familiar
# maximum-likelihood bias of a variance, like dividing by $n$ instead of $n-1$). A **closure test** measures
# all of this for *your* data: it generates many pseudo-data sets on the same $x$ grid and error bars, with
# a known $r$, refits them, and compares.

# %%
import numpy as np
import matplotlib.pyplot as plt
import gpcorr

rng = np.random.default_rng(4)

# %% [markdown]
# ## 1. One measurement to calibrate
#
# The same kind of synthetic data as in Tutorial 1, now with 15 points, a fully correlated systematic part,
# and true $r = 0.15$.

# %%
x = np.linspace(2.5, 72.5, 15)
truth = 1600 * np.exp(-x / 22) + 40
sigma = 0.06 * truth
y = gpcorr.simulate(truth, sigma, 0.15, shape="full", rng=rng)
res = gpcorr.infer_r(x, y, sigma, log_y=True)
print(res.summary())

# %% [markdown]
# ## 2. A single closure test
#
# `gpcorr.closure_test(res, r_true, shape)` uses the fitted smooth curve as the truth, adds noise with the
# chosen $r$ and correlation shape, and refits. It returns the array of $\hat r$ values.

# %%
for r_true in (0.05, 0.15, 0.5, 1.0):
    est = gpcorr.closure_test(res, r_true, shape="full", n_rep=40)
    q = np.percentile(est, [16, 50, 84])
    print(f"true r = {r_true:4.2f}  ->  r_hat median {q[1]:.3f}   68% of pseudo-experiments in [{q[0]:.3f}, {q[2]:.3f}]")

# %% [markdown]
# For smooth (here fully correlated) systematic errors the method recovers $r$ at every value: the median
# is 5–10% low, and the 68% spread is roughly ±25%.

# %% [markdown]
# ## 3. The shape of the correlation matters
#
# Below, the correlated part is generated with an RBF correlation of decreasing length. When the
# correlation length shrinks to the point spacing (here about 0.07 of the range), correlated errors become
# indistinguishable from noise and $\hat r$ climbs towards 1. **No method that uses the data alone can avoid this**: the
# information is not there.

# %%
r_true = 0.1
for length in (1.0, 0.5, 0.2, 0.1, 0.05):
    est = gpcorr.closure_test(res, r_true, shape="rbf", length=length, n_rep=30)
    q = np.percentile(est, [16, 50, 84])
    print(f"correlation length {length:4.2f}:  r_hat median {q[1]:.3f}  (68%: {q[0]:.3f}-{q[2]:.3f})   true r = {r_true}")

# %% [markdown]
# ## 4. Full calibration and a confidence belt
#
# `gpcorr.calibrate` runs closure tests over a grid of true $r$ values for several correlation shapes. It
# then reports which true values are **compatible** with the $\hat r$ you observed: those whose central 68%
# band of simulated $\hat r$ contains it. This is the frequentist (Neyman) construction of a confidence
# interval, and it accounts for the bias automatically.

# %%
cal = gpcorr.calibrate(res, r_true=(0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0),
                       shapes=("full", "rbf"), length=0.5, n_rep=40)
print(cal.summary())
cal.plot()
plt.show()

# %% [markdown]
# **How to read the plot.** Each band shows the spread of recovered $\hat r$ at a given true $r$. Draw a
# horizontal line at the observed $\hat r$ (blue): the true values where it crosses the bands are the
# compatible range (`cal.compatible`, interpolated between grid points).
#
# ## 5. Recommendations
#
# * Quote $\hat r$ **together with** its calibrated range (`cal.compatible`).
# * Ask whether the experiment could have correlated errors that change from one point to the next (for
#   example, different analysis methods used in different bins). If so, $\hat r$ is an **upper bound**
#   ("at most ~15% of the error is uncorrelated").
# * Run the calibration with at least two correlation shapes. If they disagree, the disagreement is part of
#   the uncertainty.
# * Few points (< 10) give wide intervals. Combine $\hat r$ from similar observables of the same experiment
#   if they share the same systematic sources.
# * Closure tests are cheap: rerun them whenever you change the grid, the errors or the transform.
#
# **Next:** [Tutorial 3](03_real_data_alice.ipynb) applies the method to published ALICE data and shows how
# to choose the variable and the kernel.

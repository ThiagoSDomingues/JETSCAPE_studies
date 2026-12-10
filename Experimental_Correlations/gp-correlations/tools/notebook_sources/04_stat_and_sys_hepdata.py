# %% [markdown]
# # Tutorial 4 — Separate statistical and systematic errors (HEPData)
#
# Many HEPData records publish statistical and systematic errors in separate columns. The statistical
# errors are uncorrelated by construction, and the systematic ones are "usually mostly correlated". How
# much is *mostly*? Pass the known uncorrelated part as `sigma_known`; `gpcorr` then infers the extra
# uncorrelated fraction $q$ of the **systematic** error:
#
# $$ \epsilon_i \sim \mathcal N\!\left(0,\; \sigma_{{\rm stat},i}^2 + q^2\,\sigma_{{\rm sys},i}^2\right),
# \qquad \Sigma = D_{\rm sys}[(1-q^2)\rho + q^2 I]D_{\rm sys} + \mathrm{diag}(\sigma_{\rm stat}^2). $$
#
# **Example:** CMS, mean transverse momentum versus charged multiplicity in ultra-central Pb–Pb collisions
# at 5.02 TeV (arXiv:2401.06896; HEPData ins2747107, table "Figure 3", doi:10.17182/hepdata.146016.v1/t2).
# Both axes are normalized to the 0–5% class. This measurement is used to extract the speed of sound of
# QCD matter.

# %%
import numpy as np
import matplotlib.pyplot as plt
import gpcorr

d = gpcorr.read_hepdata_csv("../examples/data/cms_meanpt_vs_nch_hepdata.csv")
print(d["columns"])
print("points:", len(d["x"]))
print("stat errors (first 5):", d["stat"][:5])
print("sys errors  (first 5):", d["sys"][:5])

# %% [markdown]
# ## 1. A subtlety: rounding
#
# Many statistical errors are printed as **0**: they round to zero at the 4 decimals given. The printed
# values themselves are rounded to $10^{-4}$, which adds an uncorrelated error of
# $10^{-4}/\sqrt{12} \approx 3\times10^{-5}$. `read_hepdata_csv` estimates it from the number of decimals
# (`d["rounding"]`). Add it in quadrature to the known uncorrelated noise.

# %%
known = np.hypot(d["stat"], d["rounding"])
res = gpcorr.infer_r(d["x"], d["y"], d["sys"], sigma_known=known)
print(res.summary())
res.plot(xlabel=r"$N_{\rm ch}/N_{\rm ch}^0$", ylabel=r"$\langle p_T\rangle/\langle p_T\rangle^0$")
plt.show()

# %% [markdown]
# **Reading.**
#
# * $q = 0$ (the published statistical errors explain all the scatter) is rejected with
#   $2\Delta\ln L \approx 85$: the points scatter **several times** more than the statistical (plus
#   rounding) errors allow.
# * That extra scatter is only about 10% of the systematic error. About 99% of the systematic variance
#   behaves as correlated, as expected.
#
# So *neither* textbook assumption is right: "statistical uncorrelated, systematic fully correlated"
# underestimates the point-to-point noise, and "everything uncorrelated" overestimates it by a large factor.

# %% [markdown]
# ## 2. What if only the total error were used?

# %%
total = np.sqrt(d["stat"] ** 2 + d["sys"] ** 2)
res_tot = gpcorr.infer_r(d["x"], d["y"], total)
print(res_tot.summary())

# %% [markdown]
# The total-error fit also finds mostly correlated errors (about 97% of the variance), with a point-to-point
# noise of the same order: a median $\hat r\,\sigma_{\rm tot} \approx 1.5\times10^{-4}$, against
# $\sqrt{\sigma_{\rm known}^2 + \hat q^2\sigma_{\rm sys}^2} \approx 0.9\times10^{-4}$ in the separated fit.
# The two models distribute the noise differently across points (proportional to $\sigma_{\rm tot}$, versus
# statistical plus a fraction of systematic). When the split is published, use it: it carries more
# information, and it gives $q = 0$ as a natural null hypothesis to test.

# %%
p2p_sep = np.sqrt(known ** 2 + res.rhat ** 2 * d["sys"] ** 2)
p2p_tot = res_tot.rhat * total
print(f"median point-to-point noise: separated {np.median(p2p_sep):.2e}   total-error fit {np.median(p2p_tot):.2e}")

# %% [markdown]
# ## 3. Calibrate

# %%
cal = gpcorr.calibrate(res, r_true=(0.0, 0.03, 0.06, 0.1, 0.15, 0.25), shapes=("full", "rbf"), n_rep=25)
print(cal.summary())
cal.plot()
plt.show()

# %% [markdown]
# Here the calibration matters. When the true $q$ is small, the known statistical noise dominates the
# scatter and $\hat q$ is pulled upward. The observed $\hat q \approx 0.10$ is therefore compatible with true
# values from about 0.02 to 0.11. The robust statement is: **at most ~10% of the systematic error is
# uncorrelated**, and $q = 0$ is excluded.
#
# **Next:** [Tutorial 5](05_using_the_covariance.ipynb) uses this result in a downstream fit (the
# speed-of-sound slope) and shows how much the covariance assumption matters.

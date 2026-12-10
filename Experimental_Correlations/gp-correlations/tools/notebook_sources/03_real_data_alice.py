# %% [markdown]
# # Tutorial 3 — Real data: ALICE Pb–Pb multiplicity and transverse energy
#
# Two published measurements in Pb–Pb collisions at $\sqrt{s_{NN}} = 2.76$ TeV, both as a function of
# centrality:
#
# | file | observable | points | reference |
# |---|---|---|---|
# | `alice_pbpb2760_dET_deta.csv` | $dE_T/d\eta$ | 22 | ALICE, PRC 94 (2016) 034903, arXiv:1603.04775 |
# | `alice_pbpb2760_dNch_deta.csv` | $dN_{\rm ch}/d\eta$ | 8 | ALICE, PRL 106 (2011) 032301, arXiv:1012.1657 |
#
# Only the total error (statistical and systematic combined) is used, as in most global analyses. This
# tutorial covers the practical choices: **which variable**, **which kernel**, and **how to tell whether
# the result is robust**.

# %%
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gpcorr

et = pd.read_csv("../examples/data/alice_pbpb2760_dET_deta.csv", comment="#")
nch = pd.read_csv("../examples/data/alice_pbpb2760_dNch_deta.csv", comment="#")
et.head()

# %% [markdown]
# ## 1. A first fit
#
# Multiplicity-like observables change fastest in central collisions. Two options help the GP, whose
# kernel has a single length scale:
#
# * `x_transform="sqrt"` uses $\sqrt{\text{centrality}}$, which stretches the central region;
# * `log_y=True` fits $\ln y$ with relative errors $\sigma/y$, which suits a positive quantity spanning an
#   order of magnitude.

# %%
res = gpcorr.infer_r(et.cent_mid, et.value, et.err, x_transform="sqrt", log_y=True)
print(res.summary())
res.plot(xlabel="centrality (%)", ylabel=r"$dE_T/d\eta$ [GeV]")
plt.show()

# %% [markdown]
# The 22 points scatter by about 15% of their error bars, so roughly 97% of the published variance behaves
# as correlated. Treating these errors as independent would overstate the information in the *shape* of
# the centrality dependence by a large factor. The pulls show no pattern, so the smooth model describes the
# data.

# %% [markdown]
# ## 2. Robustness: variable, scale and kernel
#
# $\hat r$ should not depend much on these choices. If it does, the smooth model is struggling, and the
# extra misfit is being counted as noise.

# %%
rows = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for name, d in (("dET/deta", et), ("dNch/deta", nch)):
        for xt in ("identity", "sqrt"):
            for logy in (False, True):
                for k in ("rbf", "matern52"):
                    r = gpcorr.infer_r(d.cent_mid, d.value, d.err, x_transform=xt, log_y=logy, kernel=k)
                    rows.append(dict(observable=name, x=xt, log_y=logy, kernel=k, n=r.n, r_hat=round(r.rhat, 3),
                                     lo68=round(r.interval68[0], 3), hi68=round(r.interval68[1], 3),
                                     flags="; ".join(w.split(":")[0] for w in r.warnings())))
table = pd.DataFrame(rows)
table

# %% [markdown]
# **What to look for.**
#
# * For $dE_T/d\eta$ every choice gives $\hat r \approx 0.1$–$0.2$. The result is robust.
# * For $dN_{\rm ch}/d\eta$ there are only 8 points, so intervals are wide, and the fits in plain centrality
#   with linear $y$ can be much less constrained: the curve is too steep at small centrality for one
#   length scale. Prefer the settings where the fit is stable and the pulls show no pattern.
# * A general rule: **if $\hat r$ jumps up when you change the variable, the smooth model is failing**, not
#   the errors. In one of our applications, elliptic flow $v_2$ versus linear centrality gave $\hat r = 1.6$,
#   which fell to $0.16$ with $\sqrt{\text{centrality}}$.

# %% [markdown]
# ## 3. Calibrate the result
#
# A quick calibration of the $dE_T/d\eta$ result (use `n_rep` of 50 or more for a final number):

# %%
cal = gpcorr.calibrate(res, r_true=(0.03, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5), shapes=("full", "rbf"), n_rep=25)
print(cal.summary())
cal.plot()
plt.show()

# %% [markdown]
# ## 4. The few-points case
#
# With 8 points the profile likelihood is broad. Show it explicitly, rather than quoting only $\hat r$:

# %%
r8 = gpcorr.infer_r(nch.cent_mid, nch.value, nch.err, x_transform="sqrt", log_y=True)
print(r8.summary())
r8.plot(xlabel="centrality (%)", ylabel=r"$dN_{\rm ch}/d\eta$")
plt.show()

# %% [markdown]
# ## Take-aways
#
# 1. Fit in the variable where the observable is smoothest (`x_transform`, `log_y`).
# 2. Compare at least two kernels and two variables, and report the spread.
# 3. Distrust $\hat r > 1$ and patterned pulls: they signal model failure, not underestimated errors.
# 4. With fewer than ~10 points, show the profile likelihood and calibrate.
#
# **Next:** [Tutorial 4](04_stat_and_sys_hepdata.ipynb) handles data with statistical and systematic errors
# published separately (HEPData).

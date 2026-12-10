# gpcorr

**How much of a published error bar is correlated? Infer it from the data with a Gaussian process.**

Experiments usually publish one uncertainty per data point, $\sigma_i$, but not how the uncertainties of
different points are correlated. Fits and Bayesian analyses then have to *assume* a covariance matrix,
most often a diagonal one (independent errors). `gpcorr` estimates from the data themselves how much of
each error bar behaves as **uncorrelated** point-to-point noise, and builds the corresponding covariance
matrix.

![Same error bars, different correlations](docs/img/concept.png)

*Both panels have identical error bars. On the left the errors are independent and the points scatter by
about one error bar. On the right 98% of the variance is correlated: the points move together and stay on
a smooth curve. `gpcorr` measures this difference.*

---

## Contents

- [How it works (in one minute)](#how-it-works-in-one-minute)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Reading the output](#reading-the-output)
- [Tutorials](#tutorials)
- [Using the result in your analysis](#using-the-result-in-your-analysis)
- [What the method can and cannot tell you](#what-the-method-can-and-cannot-tell-you)
- [Command-line use](#command-line-use)
- [API at a glance](#api-at-a-glance)
- [FAQ](#faq)
- [Citing](#citing)

---

## How it works (in one minute)

Take one observable measured at several values of a smooth variable $x$ (centrality, multiplicity,
$p_T$, energy, ...). Model the data as

$$
y_i = f(x_i) + \epsilon_i,\qquad f \sim \mathcal{GP},\qquad \epsilon_i \sim \mathcal{N}\!\left(0,\ r^2\sigma_i^2\right).
$$

- **$f$** is a smooth function described by a Gaussian process. It absorbs the physics **and** any
  correlated part of the experimental error. A smooth, coherent shift of all points is indistinguishable
  from slightly different physics, so the two are not separated.
- **$\epsilon_i$** is the independent scatter of the points around $f$, i.e. the **uncorrelated** part of
  the error.
- **$r$** is the uncorrelated fraction: the point-to-point scatter in units of the published error bars.
  It is found by maximizing the GP marginal likelihood (profiled over the GP hyperparameters).

| $\hat r$ | meaning |
|---|---|
| $\approx 1$ | the published errors behave as independent |
| $\approx 0.3$ | 91% of the variance ($1-r^2$) is correlated |
| $\lesssim 0.1$ | errors almost fully correlated: the points are much smoother than their error bars |
| $> 1$ | scatter larger than the errors: underestimated errors, or (more often) a smooth model that fails to follow the data |

The covariance matrix of the published errors then follows as

$$
\Sigma = D\,\big[(1-r^2)\,\rho + r^2 I\big]\,D,\qquad D=\mathrm{diag}(\sigma_i),
$$

where $\rho$ is the correlation **shape** of the correlated part. The data constrain $r$ but not $\rho$, so
`gpcorr` gives you several shapes to bracket it (see [below](#using-the-result-in-your-analysis)).

If statistical errors are published separately, pass them as `sigma_known`. `gpcorr` then infers the
uncorrelated fraction $q$ of the **systematic** error:
$\epsilon_i \sim \mathcal N(0, \sigma_{{\rm stat},i}^2 + q^2\sigma_{{\rm sys},i}^2)$.

The full derivation, written for students, is in [docs/method.md](docs/method.md) and in
[docs/gp_correlations_method.pdf](docs/gp_correlations_method.pdf).

## Installation

```bash
git clone https://github.com/<your-username>/gp-correlations.git
cd gp-correlations
pip install -e ".[plot]"            # numpy, scipy (+ matplotlib for plots)
pip install -e ".[tutorials]"       # + jupyter, to run the tutorials
```

Requires Python ≥ 3.9. The core depends only on `numpy` and `scipy`.

## Quick start

```python
import numpy as np
import gpcorr

# your data: one observable vs a smooth variable, with its published errors
x     = np.array([...])     # e.g. centrality bin centres
y     = np.array([...])     # measured values
sigma = np.array([...])     # published (total) errors

res = gpcorr.infer_r(x, y, sigma)
print(res.summary())        # r_hat, intervals, interpretation, warnings
res.plot()                  # data + smooth fit, pulls, profile likelihood

Sigma = res.covariance(shape="rbf", length=0.5)   # covariance for your likelihood
cal = gpcorr.calibrate(res)                       # closure tests: how far to trust r_hat
print(cal.summary())
```

Example output (synthetic data with true $r = 0.3$, [Tutorial 1](tutorials/01_quickstart.ipynb)):

```text
gpcorr fit: n = 20 points, kernel = rbf, x_transform = identity, log(y)
  r_hat = 0.280   68% CI [0.238, 0.337]   95% CI [0.206, 0.415]
  -> the points scatter by ~28% of the published error;
     ~92% of that variance behaves as correlated.
  kernel length scale = 1.380 of the x range (lower bound 0.079)
  2*DeltalnL vs r = 1 (fully uncorrelated errors): 26.1
```

![Diagnostic plot](docs/img/quickstart_fit.png)

## Reading the output

- **`r_hat` and the intervals.** Maximum-likelihood estimate and profile-likelihood 68%/95% intervals
  ($2\Delta\ln L = 1$ and $3.84$). "(open)" means the interval reached the edge of the scanned range.
- **`2*DeltalnL vs r = 1`.** How strongly the data reject independent errors (≈ $\chi^2_1$: 4 ≈ 2σ, 9 ≈ 3σ).
  With `sigma_known`, the null is instead $q = 0$ ("the known uncorrelated errors explain all the scatter").
- **The plot.** *Left:* the smooth GP component; thin bars are the published errors, thick bars the inferred
  uncorrelated part $\hat r\sigma_i$. *Middle:* pulls $(y-f)/\sigma$, which should scatter by $\pm\hat r$ with
  **no pattern**. *Right:* the profile likelihood.
- **Warnings** flag few points, $\hat r>1$, and a kernel length stuck at its lower bound.

## Tutorials

Executed Jupyter notebooks in [`tutorials/`](tutorials/):

| # | notebook | what you learn |
|---|---|---|
| 1 | [Quick start](tutorials/01_quickstart.ipynb) | the idea, one fit on synthetic data with a known answer, reading the diagnostics, building the covariance |
| 2 | [Closure tests](tutorials/02_closure_tests.ipynb) | how well $\hat r$ recovers a known truth; why short-range correlations bias it upward; calibrating $\hat r$ with a confidence belt |
| 3 | [Real data: ALICE](tutorials/03_real_data_alice.ipynb) | published Pb–Pb $dE_T/d\eta$ and $dN_{\rm ch}/d\eta$; choosing the variable (`x_transform`, `log_y`) and the kernel; robustness checks; the few-points case |
| 4 | [Stat + sys from HEPData](tutorials/04_stat_and_sys_hepdata.ipynb) | CMS $\langle p_T\rangle$ vs $N_{\rm ch}$; reading HEPData CSV; rounding errors; inferring the uncorrelated part of the systematic error |
| 5 | [Using the covariance](tutorials/05_using_the_covariance.ipynb) | fits with a full covariance; a coverage test that shows why the correlation **shape** matters; bracketing; several observables; lessons from a full Bayesian calibration |

New users: read 1, skim 2, then jump to the one closest to your data (3 for total errors only, 4 for
separate stat/sys).

## Using the result in your analysis

```python
variants = gpcorr.covariance_variants(res, lengths=(0.2, 0.5, 1.0))
# {'diag': ..., 'full': ..., 'rbf_0.2': ..., 'rbf_0.5': ..., 'rbf_1': ...}
for name, Sigma in variants.items():
    run_my_analysis(Sigma)       # quote the spread as a systematic uncertainty
```

Several observables from the same experiment:

```python
C = gpcorr.block_covariance([res_a, res_b], cross=[[1, 0.8], [0.8, 1]])
```

Cross-observable correlations are **not** inferred (the method sees one data set at a time). Set them
from what you know about shared systematic sources, and vary them.

Things we learned the hard way (details in [Tutorial 5](tutorials/05_using_the_covariance.ipynb)):

1. **The shape matters as much as $r$.** In a coverage test, a fully correlated $\Sigma$ ("pure
   normalization") made the error on a shape parameter **5× too small**. Independent errors made the
   normalization error 1.8× too small. A smooth, moderately short correlation (`rbf`, length 0.2–0.5) was
   honest or conservative.
2. **Model uncertainty can hide the effect.** If your model or emulator uncertainty is larger than the
   experimental *shape* uncertainty ($\approx \hat r\,\sigma$), a better experimental covariance changes
   little.
3. **Correlated errors need a model-discrepancy term.** Once the correlated part is "free", the remaining
   shape freedom ($\hat r\sigma$) can be below 1% of the value, tighter than any model's accuracy. Without a
   model-discrepancy (or emulator) covariance in the likelihood, the fit chases model artefacts.

## What the method can and cannot tell you

**It can:**

- measure the uncorrelated fraction of the published errors of one data set;
- test whether independent errors are consistent with the data;
- give a data-driven covariance for fits and Bayesian inference, plus variants to bracket its shape.

**It cannot:**

- determine the **shape** of the correlation (smooth correlated shifts look like physics);
- see correlated errors that vary **as fast as the point spacing**: they look like noise, so $\hat r$ is
  biased **upward**. If such short-range correlations are possible in your measurement, read $\hat r$ as an
  upper bound. For smooth correlations the method is nearly unbiased; check this for your grid with
  `gpcorr.calibrate`;
- infer correlations **between** different observables;
- replace the experiment's own breakdown of systematic errors. If the experiment publishes one, use it.

**Assumptions:** the observable varies smoothly with $x$ on scales larger than the point spacing (choose
$x$, `x_transform` and `log_y` accordingly); the errors are approximately Gaussian and symmetric (average
asymmetric errors first); there are enough points (≳ 8, better ≳ 15).

## Command-line use

```bash
# plain CSV with a header row (lines starting with # are skipped)
gpcorr examples/data/alice_pbpb2760_dET_deta.csv --x cent_mid --y value --sigma err \
       --transform sqrt --log-y --plot fit.png

# a HEPData CSV export: uses sys as sigma and stat (+ rounding) as sigma_known
gpcorr examples/data/cms_meanpt_vs_nch_hepdata.csv --hepdata --calibrate --json out.json
```

## API at a glance

| function | purpose |
|---|---|
| `infer_r(x, y, sigma, sigma_known=None, kernel="rbf", x_transform="identity", log_y=False, mean_degree=1)` | fit one data set; returns `RHatResult` |
| `RHatResult.summary()`, `.plot()`, `.pulls()`, `.smooth(x)` | read and check the fit |
| `RHatResult.covariance(shape, length)`, `.delta_lnL(r0)` | covariance matrix; likelihood-ratio test of a given $r$ |
| `covariance_variants(res)`, `build_covariance(...)`, `block_covariance(...)` | covariance matrices for downstream analysis |
| `closure_test(res, r_true, shape)`, `calibrate(res)` | closure tests and confidence belt for $\hat r$ |
| `simulate(truth, sigma, r, shape)` | pseudo-data with a known covariance |
| `read_hepdata_csv(path)`, `rounding_sigma(values)` | HEPData CSV reader; rounding error of printed values |

Kernels: `"rbf"` (default), `"matern52"`, `"matern32"`. All docstrings follow the numpy convention:
`help(gpcorr.infer_r)`.

## FAQ

**Which $x$ should I use?** The one in which the observable is smoothest, with points roughly evenly
spread. For centrality dependences, $\sqrt{\text{centrality}}$ (`x_transform="sqrt"`) often works much
better than centrality itself. For positive quantities spanning orders of magnitude, use `log_y=True`.

**$\hat r > 1$ — are the errors underestimated?** Usually not. Most often the GP cannot follow a rapid
change in the data, and the misfit is counted as noise. Look at the pulls; try another `x_transform`,
`log_y` or kernel. If $\hat r > 1$ survives all of these, the errors may really be too small.

**How many points do I need?** The method runs with 4, but intervals are only informative from ~8 points,
and calibration matters most below ~15.

**Can I use asymmetric errors?** Symmetrize them (average of the + and − errors). `read_hepdata_csv` does
this automatically.

**Is $\hat r$ the same for every point?** The model uses one $r$ per data set: a common fraction of each
point's error. If you suspect it changes with $x$ (e.g. statistics-dominated peripheral bins), fit the
ranges separately.

**Why a GP and not a polynomial fit?** A GP does not force a functional form, and its marginal likelihood
balances smoothness against noise automatically. With a polynomial, $\hat r$ would depend on the chosen degree.

## Repository layout

```text
src/gpcorr/         the package (core, covariance, closure, plotting, io, cli)
tutorials/          executed Jupyter notebooks
examples/data/      published data used in the tutorials (with references)
docs/               method description, figures
tests/              pytest suite
tools/              notebook sources and builders (python tools/build_notebooks.py)
```

## Citing

If you use `gpcorr`, please cite this repository (see [CITATION.cff](CITATION.cff)).

The example data are published results: ALICE, PRL 106 (2011) 032301 [arXiv:1012.1657] and PRC 94 (2016)
034903 [arXiv:1603.04775]; CMS, arXiv:2401.06896, HEPData doi:10.17182/hepdata.146016.v1/t2. Cite the
original publications if you use them.

## License

MIT — see [LICENSE](LICENSE).

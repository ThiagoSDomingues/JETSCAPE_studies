# The method, step by step

This page explains what `gpcorr` computes and why. It assumes basic statistics (Gaussian distributions,
likelihoods) and no prior experience with Gaussian processes. A longer version, with a closure test
worked out by hand, is in [gp_correlations_method.pdf](gp_correlations_method.pdf).

## 1. Correlated and uncorrelated errors

A measurement $y_i$ at point $x_i$ ($i = 1,\dots,n$) has an error $\delta_i = y_i - y_i^{\rm true}$. Its
statistics are described by the covariance matrix

$$ \Sigma_{ij} = \langle \delta_i \delta_j \rangle . $$

The published error bars give only the diagonal, $\Sigma_{ii} = \sigma_i^2$. Split each error into an
uncorrelated part (independent from point to point, e.g. statistical) and a correlated part (shared
between points, e.g. a normalization):

$$ \delta_i = \delta_i^{\rm unc} + \delta_i^{\rm corr},\qquad
\langle (\delta_i^{\rm unc})^2\rangle = r^2\sigma_i^2,\qquad
\langle (\delta_i^{\rm corr})^2\rangle = (1-r^2)\sigma_i^2 . $$

With a correlation matrix $\rho$ for the correlated part ($\rho_{ii}=1$),

$$ \Sigma = D\,[(1-r^2)\rho + r^2 I]\,D,\qquad D = \mathrm{diag}(\sigma_1,\dots,\sigma_n). $$

The diagonal of $\Sigma$ is $\sigma_i^2$ whatever $r$ is: the published error bars are kept, and only
their correlations are modelled.

## 2. The key observation

If $\rho$ varies slowly with $x$ (the usual case for systematic errors), the correlated part shifts
neighbouring points **together**. The data then lie on a smooth curve, displaced from the truth. Only the
uncorrelated part makes points scatter **relative to each other**. So:

> the point-to-point scatter of the data, compared with the error bars, measures $r$.

To measure "scatter around a smooth curve" without choosing a functional form for the curve, we use a
Gaussian process.

## 3. Gaussian processes in two paragraphs

A Gaussian process (GP) is a probability distribution over functions. Saying $f \sim \mathcal{GP}(m, k)$
means that for any set of points the values $f(x_1),\dots,f(x_n)$ are jointly Gaussian, with mean
$m(x_i)$ and covariance $k(x_i, x_j)$. The kernel $k$ encodes smoothness. `gpcorr` uses

$$ k_{\rm RBF}(x, x') = A^2 \exp\!\left[-\frac{(x-x')^2}{2L^2}\right] $$

(or Matérn kernels), where $A$ sets the size of the deviations from the mean and $L$ the distance over
which $f$ changes appreciably. The mean is a polynomial (linear by default) whose coefficients are
integrated over with a broad Gaussian prior. This is equivalent to adding $b^2 H H^{\mathsf T}$ to the
kernel, where $H$ holds the polynomial basis.

If the data are $y_i = f(x_i) + \epsilon_i$ with independent Gaussian noise
$\epsilon_i \sim \mathcal N(0, s_i^2)$, then $y$ is Gaussian with covariance
$K + \mathrm{diag}(s^2)$, where $K_{ij} = k(x_i,x_j) + b^2(HH^{\mathsf T})_{ij}$. The **marginal likelihood**

$$ \ln L(A, L, r) = -\tfrac12\, y^{\mathsf T} C^{-1} y - \tfrac12 \ln\det C - \tfrac n2\ln 2\pi,
\qquad C = K(A,L) + \mathrm{diag}(\sigma_{\rm known}^2 + r^2\sigma^2), $$

tells how probable the data are for given $(A, L, r)$. It balances two things automatically. A wiggly $f$
(small $L$) fits the points closely but is penalized by the determinant term. A large noise $r$ explains
the scatter but makes every data set equally likely, which is also penalized.

## 4. What `infer_r` does

1. **Scale.** Transform $x$ (`x_transform`), then map it to $u \in [0,1]$. Optionally take $\ln y$ with
   errors $\sigma/y$ (`log_y`). Standardize $y$ (subtract the mean, divide by the standard deviation),
   scaling $\sigma$ by the same factor. Length scales are therefore fractions of the data range.
2. **Profile.** For each $r$ on a grid in $[0.01, 1.5]$, maximize $\ln L$ over $(A, L)$, with
   $L \ge L_{\min}$ = 1.5 × the median point spacing. The bound stops $f$ from wiggling between neighbouring
   points and absorbing the noise.
3. **Estimate.** $\hat r$ maximizes the profile $\ln L_p(r)$. The intervals are where
   $2[\ln L_p(\hat r) - \ln L_p(r)] \le 1$ (68%) and $\le 3.84$ (95%).
4. **Test.** $2\Delta\ln L$ between $\hat r$ and $r=1$ (independent errors) or $r=0$ (only the known errors)
   is approximately $\chi^2_1$-distributed under that null.

## 5. Why $f$ absorbs the correlated error, and why that is fine

The GP cannot tell a smooth correlated shift from smooth physics. This is not a defect of the method:
the information is simply not in a single data set. It means that

* $r$ is identifiable (it is set by the roughness of the data), but
* $\rho$ is **not**: every smooth correlated shape gives the same data. You must bracket it
  (`covariance_variants`) or obtain it from the experiment.

## 6. Biases, and how closure tests fix them

* For smooth correlations $\hat r$ is nearly unbiased: a few percent low with few points (the usual
  maximum-likelihood bias of a variance).
* Correlated errors that vary on scales comparable to the point spacing look like noise, so $\hat r$ is
  biased **upward**.
* If the GP cannot follow a fast change in the physics (wrong variable or kernel), the misfit is also
  counted as noise: $\hat r$ is again too large, sometimes above 1.
* With few points, $\hat r$ fluctuates a lot.

`calibrate` generates pseudo-data on your grid with known $r$ and several correlation shapes, refits
them, and reports which true $r$ are compatible with the observed $\hat r$ (a 68% Neyman belt). Use the
result as your final statement about $r$.

## 7. From $\hat r$ to a likelihood

Use $\Sigma$ in place of the diagonal covariance in your $\chi^2$ or Gaussian likelihood:

$$ \chi^2 = (y - m(\theta))^{\mathsf T}\, \big[\Sigma + \Sigma_{\rm model}\big]^{-1} (y - m(\theta)). $$

Include $\Sigma_{\rm model}$ (emulator, model-discrepancy, theory) whenever you use correlated experimental
errors: correlations remove the freedom to shift the data coherently, and an imperfect model then gets
over-constrained. Repeat the analysis with several $\rho$ and quote the spread.

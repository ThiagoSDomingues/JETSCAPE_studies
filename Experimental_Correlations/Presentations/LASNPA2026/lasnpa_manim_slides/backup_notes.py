"""Speaker notes for the static backup slides (B1..B34), in the order of backup/backup.tex.

Used by talk.py (scene S11Backup: notes in the reveal.js speaker view) and by make_guide.py (speaker guide).
Each entry: (short title, when to show it, what to say).
"""
NOTES = [
    ("Backup index", "Any question: jump here, then to the slide.",
     "In the PDF every line is a link, and every backup page has a link back to this index (bottom left). "
     "In the HTML use the slide overview (Esc or O) or type the page: B-number + 14 main slides + 1."),
    # ---- A. the talk in detail
    ("Where σ enters the likelihood", "'What exactly do you mean by the covariance?' / slides 3, 6.",
     "The likelihood has the inverse covariance in it. The experiments give us the diagonal; the off-diagonal part is "
     "set to zero by default. That is a choice, not a measurement. With a diagonal matrix the formula reduces to the "
     "chi-square sum shown on slide 3."),
    ("Two points, effective N", "'Do correlations just make the errors bigger?' / slide 4.",
     "No. For two points the sum becomes less certain and the difference more certain. With twelve points and rho 0.95 "
     "there is effectively one measurement of the level, but every change of shape is measured with an error about "
     "four times smaller. Parameters tied to the level broaden, those tied to the shape narrow."),
    ("Extreme example: numbers", "'Is the extreme example rigged?' / slide 5.",
     "The setup is on the slide. The data are one draw from the rho = 0.95 case, and the result is not a lucky draw: "
     "over many draws model A is rescued in 86% and model B excluded beyond 5 sigma in 97.5%. It is a toy: it shows "
     "what is possible, not what happens in the ALICE data."),
    ("Sources of correlation", "'Why would statistical errors be correlated?' / slide 6.",
     "Systematics act on many points at once. Statistical errors are correlated too in heavy-ion data: the same events "
     "enter several bins and observables, centrality classes share their definition, unfolding mixes bins. So we split "
     "correlated versus uncorrelated, not systematic versus statistical."),
    ("Correlated vs. uncorrelated part", "'What exactly is r?' / slide 7.",
     "r is the uncorrelated fraction of the error bar, so r squared is the uncorrelated fraction of the variance. r = 0.13 "
     "means 98% of the variance is correlated. The method separates smooth from scatter, not truth from error: the "
     "physics trend and the correlated error are both smooth."),
    # ---- B. method
    ("GP with a noise term", "'What kernel, what settings?' / slide 8.",
     "Squared-exponential kernel plus a quadratic trend, noise r times the quoted error. For ALICE we fit the log of "
     "the data versus square root of centrality, minimum length 0.15, one r per observable group, and maximize over "
     "amplitude and length for each r: a profile likelihood."),
    ("Marginal likelihood", "'Why is r not just the smallest/largest value?' / slide 9.",
     "The GP marginal likelihood has a fit term and a complexity term. Too small an r: the smooth curve cannot pass "
     "through every point. Too large: the model expects scatter that is not there and pays in the determinant. The "
     "minimum is where expected and observed scatter match."),
    ("Sampling pseudo-data", "'How did you generate the pseudo-data?' / slide 10.",
     "Cholesky factor of the covariance times standard normal numbers. Three shapes of the correlated part; the "
     "method is not told which one."),
    ("Proof of concept: numbers", "'How precise, any bias?' / slide 10.",
     "Unbiased for the fully correlated and long-range cases; for short range, comparable to a few bins, a slight upward "
     "bias, which makes the correlation, if anything, underestimated. Precision 0.02 to 0.15 from one data set."),
    ("What the data can and cannot tell", "'Can you get the full covariance?'",
     "No. One data set fixes how much is uncorrelated. It cannot fix the shape of the correlated part or correlations "
     "between observables: those look like physics. Extra handles: uncertainties of ratios, multiple experiments, "
     "systematics by source. Until then we vary them as assumptions."),
    # ---- C. ALICE and QGP analysis
    ("Data set and references", "'Which data exactly?' / slide 11.",
     "110 points from five ALICE papers, the JETSCAPE selection and binning: multiplicity, transverse energy, "
     "identified yields and mean pT, pT fluctuations, v2, v3, v4. Total uncertainty only."),
    ("Inferring r and closure", "'How robust is r?' / slide 11.",
     "The intervals per group are on the slide. The closure test with the same bins and errors separates the cases. "
     "The one sensitivity: flows versus c instead of square root of c read the steep v2 rise as noise. That is why we "
     "call r an upper estimate."),
    ("All observables vs. smooth fit", "'Show me all twelve observables.'",
     "Every observable: the data minus the smooth fit, inside the grey quoted uncertainty. The points sit deep inside "
     "the bands everywhere."),
    ("Bayesian setup and runs", "'Which model, emulator, sampler, runs?' / slide 12.",
     "JETSCAPE model, 17 parameters, public Summer School emulators with the PCA truncation error added, emcee with "
     "mixed moves. Eight runs; only the experimental covariance changes. C runs are assumed covariances, D runs use the "
     "measured r with the shape varied."),
    ("Correlation models", "'Which correlation shapes did you assume?'",
     "Compound symmetry, RBF in centrality, fully correlated, and a factor between observables of the same group. The "
     "JETSCAPE ansatz uses the bin index and has no uncorrelated part. The data fix r; the rest is varied."),
    ("Correlation matrices", "'What do the matrices look like?'",
     "The four matrices side by side. Note the striped blocks of the JETSCAPE ansatz: bins of differently binned "
     "observables are correlated by index, not by centrality."),
    ("All runs", "'And the other runs?' / slide 12.",
     "Chi-square per point, largest shift, T_sw width, eta/s band widths for all eight runs. Measured r: T_sw +1.0 to "
     "+1.4 sigma except fully correlated, where the normalization N moves. r = 0 gives 4 sigma but chi-square per point "
     "4.2: no room for the observed scatter."),
    ("All parameters", "'Do other parameters move?'",
     "Shift of each posterior median and change of width, all parameters. T_sw is the one that moves consistently."),
    ("Shear and bulk viscosity", "'Show me eta/s and zeta/s for all runs.'",
     "Assumed models on the left, data-informed on the right. eta/s band changes by at most 7% with the measured r."),
    ("Corner plot", "'Do the correlations between parameters change?'",
     "Selected parameters, standard versus measured correlations. The T_sw marginal shifts and widens; the others "
     "change little."),
    ("Numerical checks", "'Can you trust the emulator and the sampler?'",
     "Emulator reproduces scikit-learn to 1e-13. PCA truncation error included in all runs. Mixed sampler reproduces "
     "the reference widths to 5%; Monte Carlo error 0.03 sigma. No reweighting: full MCMC for every run."),
    ("Why T_sw?", "'Why is T_sw the parameter that moves?'",
     "T_sw is fixed by hadron chemistry and momenta: yields and mean pT, the groups with the smallest r. With "
     "independent errors the common level pins it; with correlations the level is cheap and only the centrality "
     "dependence costs. Say clearly: this is our interpretation; the attribution study is in progress."),
    ("JETSCAPE App. D", "'JETSCAPE already did this; why does eta/s not broaden like their Fig. 23?'",
     "They assumed one correlation model, with RHIC and LHC data, and found broader eta/s. Here only Pb-Pb 2.76 TeV; "
     "their ansatz gives T_sw +1.4 sigma and a worse fit. Our difference: we measure the uncorrelated part from the "
     "data. The multi-system case is a next step."),
    # ---- D. scaled spectra
    ("Scaled spectra: table", "'Details of the scaled-spectra result?' / slide 13.",
     "Eight alternative covariances. All give the same small nucleon width, and the tension with integrated observables "
     "is equal or stronger. Chi-square per point 0.09 with the original errors: they look inflated."),
    ("Propagation to scaled spectra", "'How did you get the correlated errors?' / slide 13.",
     "Linear propagation of the spectrum uncertainties to the scaled variable, including the shift of x_T with mean "
     "pT; normalization mostly cancels. Checked with a non-linear Monte Carlo to 1 to 3%."),
    # ---- E. questions
    ("Q: physics not smooth?", "'What if the physics is not smooth?'",
     "Then real structure is read as noise and r goes up: the correlation is underestimated, so the estimate is "
     "conservative. We check pulls and the variable; the v2 example shows the effect."),
    ("Q: between observables?", "'What about v2-v3 or yield-mean pT correlations?'",
     "Not identifiable one observable at a time. We varied them: 0 versus 0.8 within a group gives T_sw +1.0 to +1.4 "
     "sigma. It is the main open input; ratios or experimental input can constrain it."),
    ("Q: ask the experiments?", "'Why not just ask the experiments?'",
     "We do, it is our last-slide request. But existing data were published without covariances; our method works with "
     "what is published and also tests the published uncertainty model."),
    ("Q: inflated error bars?", "'Could overestimated errors mimic correlation?'",
     "Yes, the method takes the total error as given. The fit distinguishes them: with overestimated errors the "
     "chi-square stays far below one per point for any model. ALICE: 0.69 with measured r, consistent. Scaled spectra: "
     "0.09, a flag. Full answer: errors on errors, Cowan 2019."),
    ("Q: model discrepancy?", "'Isn't this just model discrepancy?'",
     "In the likelihood both look like a smooth correlated covariance and can partly compensate. The r = 0 run fails "
     "because the model cannot follow the data shapes that precisely. Adding a separate discrepancy term is a next step."),
    ("Q: marginalizing r, coverage", "'Why fix r? Coverage? What next?'",
     "r is fixed at its best value for this proof of concept; the final analysis treats r, the length and the "
     "cross-observable factor as nuisance parameters with priors. Coverage on physics parameters is the next test, then "
     "multi-system data and model discrepancy."),
    ("PSD of the ansatz", "'Is the matrix always positive definite?'",
     "Product of two valid kernels, Schur product theorem; the uncorrelated part makes it positive definite."),
    ("References", "Anyone asking for a reference.",
     "All data and method references. Our own results are marked as work in progress."),
]

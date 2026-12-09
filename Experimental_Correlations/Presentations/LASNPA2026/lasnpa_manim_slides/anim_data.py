"""Numbers behind the manim-slides animations (all computed, nothing drawn by hand)."""
import json, numpy as np
from scipy.stats import chi2, norm
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

out = {}
# ---------------- extreme example: rescue and kill ----------------
N = 12; x = np.arange(1, N + 1.0)
f = 3.0 * np.exp(-x / 9.0) + 0.4                 # smooth "measured" trend
srel = 0.08                                       # 8% error bars
sig = srel * f
# data drawn from the rho = 0.95 covariance: model A + common 2.3 sigma shift (= f) + uncorrelated part
data = f + np.sqrt(1 - 0.95) * sig * np.random.default_rng(0).standard_normal(N)
modelA = f * (1 - 2.3 * srel)                            # right shape, 2.3 sigma low everywhere
w = np.sin(2 * np.pi * (x - 1) / (N - 1) * 1.0)
modelB = f * (1 - 0.85 * srel * w)                       # passes through every bar, wrong shape
xf = np.linspace(0.6, N + 0.4, 120); ff = 3.0 * np.exp(-xf / 9.0) + 0.4
wf = np.sin(2 * np.pi * (xf - 1) / (N - 1))
rhos = np.linspace(0, 0.95, 96)
def chi2_of(m, rho):
    C = np.outer(sig, sig) * (rho + (1 - rho) * np.eye(N))
    d = data - m
    return float(d @ np.linalg.solve(C, d))
def Z(c):
    p = chi2.sf(c, N)
    return float(min(norm.isf(max(p, 1e-300)), 99.0))
def P(c):
    return float(chi2.sf(c, N))
ex = dict(x=x.tolist(), data=data.tolist(), sig=sig.tolist(), A=modelA.tolist(), B=modelB.tolist(),
          xf=xf.tolist(), Af=(ff * (1 - 2.3 * srel)).tolist(), Bf=(ff * (1 - 0.85 * srel * wf)).tolist(),
          rho=rhos.tolist(), chiA=[chi2_of(modelA, r) for r in rhos], chiB=[chi2_of(modelB, r) for r in rhos])
ex["ZA"] = [Z(c) for c in ex["chiA"]]; ex["ZB"] = [Z(c) for c in ex["chiB"]]
ex["pA"] = [P(c) for c in ex["chiA"]]; ex["pB"] = [P(c) for c in ex["chiB"]]
out["extreme"] = ex
print("p A:", ex["pA"][0], ex["pA"][-1], " p B:", ex["pB"][0], ex["pB"][-1])
print("A: chi2/N", round(ex["chiA"][0] / N, 2), "->", round(ex["chiA"][-1] / N, 2), " Z", round(ex["ZA"][0], 1), "->", round(ex["ZA"][-1], 1))
print("B: chi2/N", round(ex["chiB"][0] / N, 2), "->", round(ex["chiB"][-1] / N, 2), " Z", round(ex["ZB"][0], 1), "->", round(ex["ZB"][-1], 1))

# ---------------- GP explainer + marginal-likelihood scan ----------------
rbf = lambda a, b, l: np.exp(-np.subtract.outer(a, b) ** 2 / (2 * l ** 2))
pT = np.linspace(0.3, 3.0, 30); s = 0.05 + 0.02 * pT
rtrue = 0.25
rng = np.random.default_rng(21)
Ctrue = np.outer(s, s) * ((1 - rtrue ** 2) * rbf(pT, pT, 1.2) + rtrue ** 2 * np.eye(30))
y = np.linalg.cholesky(Ctrue + 1e-12 * np.eye(30)) @ rng.standard_normal(30)
P = np.vstack([np.ones_like(pT), pT, pT ** 2]).T * 0.3; Kp = P @ P.T
def nll(p, r):
    A, L = np.exp(p)
    K = Kp + A ** 2 * rbf(pT, pT, L) + np.diag((r * s) ** 2) + 1e-12 * np.eye(30)
    cf = cho_factor(K, lower=True)
    return 0.5 * y @ cho_solve(cf, y) + np.log(np.diag(cf[0])).sum()
rgrid = np.geomspace(0.04, 1.2, 70)
xs = np.linspace(0.3, 3.0, 120); Pf = np.vstack([np.ones_like(xs), xs, xs ** 2]).T * 0.3
fits, prof = [], []
for r in rgrid:
    b = min((minimize(nll, s0, args=(r,), method="L-BFGS-B",
                      bounds=[(np.log(1e-4), np.log(1.0)), (np.log(0.3), np.log(5.0))])
             for s0 in [(np.log(0.05), np.log(0.6)), (np.log(0.1), np.log(1.5))]), key=lambda o: o.fun)
    A, L = np.exp(b.x)
    K = Kp + A ** 2 * rbf(pT, pT, L) + np.diag((r * s) ** 2)
    Ks = Pf @ P.T + A ** 2 * rbf(xs, pT, L)
    mu = Ks @ np.linalg.solve(K, y)
    fits.append(mu.tolist()); prof.append(float(b.fun))
prof = np.array(prof); d2 = 2 * (prof - prof.min())
rbest = float(rgrid[np.argmin(prof)])
ok = rgrid[d2 <= 1]
print("GP scan: true r", rtrue, "inferred", round(rbest, 3), "68%", round(ok.min(), 3), round(ok.max(), 3))
# prior draws for the explainer (fixed seed)
rng = np.random.default_rng(4)
draws = [(np.linalg.cholesky(0.06 ** 2 * rbf(xs, xs, 0.6) + 1e-10 * np.eye(120)) @ rng.standard_normal(120)).tolist() for _ in range(6)]
draws_short = [(np.linalg.cholesky(0.06 ** 2 * rbf(xs, xs, 0.12) + 1e-10 * np.eye(120)) @ rng.standard_normal(120)).tolist() for _ in range(3)]
out["gp"] = dict(pT=pT.tolist(), s=s.tolist(), y=y.tolist(), rtrue=rtrue, rgrid=rgrid.tolist(), d2=d2.tolist(),
                 rbest=rbest, r68=[float(ok.min()), float(ok.max())], xs=xs.tolist(), fits=fits,
                 draws=draws, draws_short=draws_short)
json.dump(out, open("anim_data.json", "w"))

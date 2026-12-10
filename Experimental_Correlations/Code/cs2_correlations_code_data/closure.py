"""Closure test on the real x grids / error bars: truth = GP smooth fit of the data,
noise drawn with known r and shape; refit r_hat (free 3-parameter ML fit)."""
import json, numpy as np
from scipy.optimize import minimize
from gp_rhat import load_sets, neg_lml, k_lin, k_rbf
from cs2_impact import rbf
sets = load_sets(); rh = json.load(open("rhat_results.json"))
def fit_free(x, y, s, Lmin):
    span = x.max() - x.min(); best = None
    for lL0 in (np.log(2 * Lmin), np.log(span / 4)):
        for r0 in (0.1, 0.4):
            q = minimize(lambda p: neg_lml(p[0], p[1], p[2], x, y, s, "rbf"), [np.log(5e-3), lL0, r0],
                         method="L-BFGS-B", bounds=[(np.log(1e-6), 0), (np.log(Lmin), np.log(10 * span)), (0.01, 1.6)])
            if best is None or q.fun < best.fun: best = q
    return best.x[2]
rng = np.random.default_rng(3)
res = {}
for name in ["CMS", "ALICE II", "ALICE IX"]:
    d = sets[name]; x = d["x"]; y = np.log(d["y"]); s = d["s"] / d["y"]
    info = rh[name]["rbf"]; Lmin = info["Lmin"]
    K = k_lin(x) + k_rbf(x, info["A"], info["L"]); Ky = K + info["rhat"] ** 2 * np.diag(s ** 2)
    truth = K @ np.linalg.solve(Ky, y)
    D = np.diag(s); res[name] = {}
    for r in (0.05, 0.1, 0.2, 0.4):
        for shape, rho in (("full", np.ones((len(x), len(x)))), ("rbf0.05", rbf(x, 0.05)), ("rbf0.02", rbf(x, 0.02))):
            S = D @ ((1 - r ** 2) * rho + r ** 2 * np.eye(len(x))) @ D
            Lc = np.linalg.cholesky(S + 1e-16 * np.eye(len(x)))
            est = [fit_free(x, truth + Lc @ rng.standard_normal(len(x)), s, Lmin) for _ in range(40)]
            q = np.percentile(est, [16, 50, 84])
            res[name][f"{r}|{shape}"] = q.tolist()
            print(f"{name:9s} r={r:.2f} {shape:8s} -> median {q[1]:.3f}  68% [{q[0]:.3f},{q[2]:.3f}]", flush=True)
json.dump(res, open("closure_results.json", "w"))

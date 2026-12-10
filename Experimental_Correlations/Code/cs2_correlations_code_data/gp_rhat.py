"""GP inference of the uncorrelated fraction r = sigma_unc/sigma_tot for the
<pT>-vs-Nch data of CMS (2401.06896) and ALICE (2506.10394).

Model (in y = ln(<pT>/<pT>^0), errors relative):
    y ~ N(0, K_lin + K_smooth(A, L) + r^2 diag(sigma_tot^2))
K_smooth = RBF (default) or Matern-5/2 (robustness). Hyperparameters by
maximizing the marginal likelihood; profile-likelihood 68% interval for r.
"""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve


def k_rbf(x, A, L):
    d = x[:, None] - x[None, :]
    return A ** 2 * np.exp(-d ** 2 / (2 * L ** 2))


def k_m52(x, A, L):
    d = np.abs(x[:, None] - x[None, :]) * np.sqrt(5) / L
    return A ** 2 * (1 + d + d ** 2 / 3) * np.exp(-d)


def k_lin(x, s0=1.0, s1=1.0):
    xm = x.mean()
    return s0 ** 2 + s1 ** 2 * np.outer(x - xm, x - xm)


KERNELS = {"rbf": k_rbf, "m52": k_m52}


def neg_lml(lA, lL, r, x, y, s, kern):
    K = k_lin(x) + KERNELS[kern](x, np.exp(lA), np.exp(lL)) + r ** 2 * np.diag(s ** 2)
    K += 1e-14 * np.eye(len(x))
    try:
        cf = cho_factor(K, lower=True)
    except np.linalg.LinAlgError:
        return 1e10
    return 0.5 * y @ cho_solve(cf, y) + np.log(np.diag(cf[0])).sum()


def fit_AL(r, x, y, s, kern, Lmin):
    span = x.max() - x.min()
    best = None
    for lA0 in (np.log(1e-3), np.log(1e-2)):
        for lL0 in (np.log(Lmin * 2), np.log(span / 4), np.log(span)):
            res = minimize(lambda q: neg_lml(q[0], q[1], r, x, y, s, kern), [lA0, lL0],
                           method="L-BFGS-B",
                           bounds=[(np.log(1e-6), np.log(1.0)), (np.log(Lmin), np.log(10 * span))])
            if best is None or res.fun < best.fun:
                best = res
    return best


def infer_r(x, y, s, kern="rbf", Lmin=None, rgrid=None):
    """Profile likelihood in r. Lmin: smallest allowed length scale (default 1.5 x median bin spacing)."""
    dx = np.median(np.diff(np.sort(x)))
    Lmin = Lmin or 1.5 * dx
    rgrid = np.linspace(0.02, 1.6, 80) if rgrid is None else rgrid
    prof, pars = [], []
    for r in rgrid:
        b = fit_AL(r, x, y, s, kern, Lmin)
        prof.append(-b.fun); pars.append(b.x)
    prof = np.array(prof)
    i = int(np.argmax(prof))
    # refine around max
    fine = np.linspace(rgrid[max(i - 1, 0)], rgrid[min(i + 1, len(rgrid) - 1)], 21)
    pf = np.array([-fit_AL(r, x, y, s, kern, Lmin).fun for r in fine])
    j = int(np.argmax(pf)); rhat, pmax = fine[j], pf[j]
    allr = np.r_[rgrid, fine]; allp = np.r_[prof, pf]; o = np.argsort(allr)
    allr, allp = allr[o], allp[o]
    inside = allr[allp >= pmax - 0.5]
    b = fit_AL(rhat, x, y, s, kern, Lmin)
    return dict(rhat=float(rhat), lo=float(inside.min()), hi=float(inside.max()),
                A=float(np.exp(b.x[0])), L=float(np.exp(b.x[1])), Lmin=float(Lmin),
                profile_r=allr.tolist(), profile=(allp - pmax).tolist())


def load_sets():
    sets = {}
    c = np.loadtxt("cms_fig3.txt")
    x, y, su, sd, st = c.T
    stat = np.where(np.isnan(st), 0.0, st)
    stot = np.sqrt(((su + np.abs(sd)) / 2) ** 2 + stat ** 2)
    stot[-1] = np.sqrt(su[-1] ** 2 + stat[-1] ** 2)   # last point: band edge ill-defined below
    sets["CMS"] = dict(x=x, y=y, s=stot, fitmin=1.14, strict=True)
    a = json.load(open("alice_fig4.json"))
    for k, v in a.items():
        r = np.array(v["rows"])
        sets["ALICE " + k] = dict(x=r[:, 0], y=r[:, 1], s=0.5 * (r[:, 2] + r[:, 3]), fitmin=1.0, strict=False)
    return sets


if __name__ == "__main__":
    sets = load_sets()
    out = {}
    for name, d in sets.items():
        x, y, s = d["x"], np.log(d["y"]), d["s"] / d["y"]
        out[name] = {}
        for kern in ("rbf", "m52"):
            res = infer_r(x, y, s, kern)
            out[name][kern] = res
            print(f"{name:11s} {kern}: r_hat = {res['rhat']:.3f} [{res['lo']:.3f}, {res['hi']:.3f}]  "
                  f"L = {res['L']:.3f} (Lmin {res['Lmin']:.3f})  A = {res['A']:.2e}  n = {len(x)}", flush=True)
    json.dump(out, open("rhat_results.json", "w"))

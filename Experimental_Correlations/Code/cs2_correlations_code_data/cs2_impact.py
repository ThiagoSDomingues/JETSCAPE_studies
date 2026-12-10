"""Impact of the inferred correlations on the extracted c_s^2.

For each data set: fit c_s^2 (knee parameters fixed) by generalized least squares
with several covariances built from the published total errors D:
  diag_tot  : D^2                         (what a naive fit to HEPData points does)
  unc_only  : r^2 D^2                     (uncorrelated part only ~ "stat-like")
  corr_full : D[(1-r^2) 1 + r^2 I]D       (correlated part fully correlated)
  corr_rbf_l: D[(1-r^2) RBF(l) + r^2 I]D  (correlated part with length l in Nch/Nch0)
sigma(c) from the linearized GLS: (J^T S^-1 J)^-1.
"""
import json
import numpy as np
from scipy.optimize import least_squares
from common import model, ALICE_KNEE
from gp_rhat import load_sets

CMS_KNEE = {"drawn": (1.1209, 0.0187), "c241": (1.1245, 0.0220), "quoted": (1.11, 0.0272)}
PUB = {"CMS": (0.241, 0.002, 0.016)}
ALICE_STAT_SYST = {"I": (0.1369, 0.0007, 0.0015), "II": (0.1795, 0.0018, 0.0083),
                   "III": (0.4374, 0.0006, 0.0184), "V": (0.1773, 0.0013, 0.0066),
                   "VI": (0.1873, 0.0025, 0.0143), "VII": (0.2083, 0.0024, 0.0249),
                   "VIII": (0.1473, 0.0023, 0.0119), "IX": (0.1146, 0.0028, 0.0065)}
for k, v in ALICE_STAT_SYST.items():
    PUB["ALICE " + k] = v


def rbf(x, l):
    return np.exp(-(x[:, None] - x[None, :]) ** 2 / (2 * l ** 2))


def covs(x, s, r):
    D = np.diag(s)
    I = np.eye(len(x))
    out = {"diag_tot": D @ D, "unc_only": r ** 2 * D @ D,
           "corr_full": D @ ((1 - r ** 2) * np.ones((len(x), len(x))) + r ** 2 * I) @ D}
    for l in (0.02, 0.05, 0.1, 0.3):
        out[f"corr_rbf_{l}"] = D @ ((1 - r ** 2) * rbf(x, l) + r ** 2 * I) @ D
    return out


def gls(x, y, S, nk, sk, c0=0.2):
    Li = np.linalg.cholesky(np.linalg.inv(S))          # S^-1 = Li Li^T
    res = least_squares(lambda c: Li.T @ (model(c[0], x, nk, sk) - y), [c0])
    c = res.x[0]
    h = 1e-6
    J = (model(c + h, x, nk, sk) - model(c - h, x, nk, sk)) / (2 * h)
    sig = 1 / np.sqrt(J @ np.linalg.solve(S, J))
    r = model(c, x, nk, sk) - y
    chi2 = r @ np.linalg.solve(S, r)
    return c, sig, chi2, len(x) - 1


if __name__ == "__main__":
    sets = load_sets()
    rh = json.load(open("rhat_results.json"))
    table = {}
    for name, d in sets.items():
        m = (d["x"] > d["fitmin"]) if d["strict"] else (d["x"] >= d["fitmin"])
        x, y, s = d["x"][m], d["y"][m], d["s"][m]
        knees = {"drawn": CMS_KNEE["drawn"], "c241": CMS_KNEE["c241"]} if name == "CMS" \
            else {"pub": ALICE_KNEE[name.split()[1]]}
        r_info = rh[name]["rbf"]
        table[name] = {"rhat": r_info, "n_fit": int(m.sum()), "fits": {}}
        for kn, (nk, sk) in knees.items():
            for rlab, r in (("rhat", r_info["rhat"]), ("lo", r_info["lo"]), ("hi", r_info["hi"])):
                for clab, S in covs(x, s, r).items():
                    if rlab != "rhat" and clab == "diag_tot":
                        continue
                    c, sig, chi2, ndf = gls(x, y, S, nk, sk)
                    table[name]["fits"][f"{kn}|{rlab}|{clab}"] = dict(c=c, sig=sig, chi2=chi2, ndf=ndf)
        # print summary for main knee choice
        kn = list(knees)[0]
        f = table[name]["fits"]
        base = f[f"{kn}|rhat|diag_tot"]
        pub = PUB[name]
        print(f"\n{name}  (n_fit={m.sum()}, r_hat={r_info['rhat']:.3f} [{r_info['lo']:.3f},{r_info['hi']:.3f}], knee={kn})"
              f"   published: {pub[0]:.4f} +- {pub[1]:.4f} (stat) +- {pub[2]:.4f} (syst)")
        for clab in ("diag_tot", "unc_only", "corr_full", "corr_rbf_0.02", "corr_rbf_0.05", "corr_rbf_0.1", "corr_rbf_0.3"):
            q = f[f"{kn}|rhat|{clab}"]
            print(f"   {clab:14s} c = {q['c']:.4f} +- {q['sig']:.4f}   shift/sig_diag = {(q['c']-base['c'])/base['sig']:+6.2f}"
                  f"   sig/sig_diag = {q['sig']/base['sig']:5.2f}   chi2/ndf = {q['chi2']:.1f}/{q['ndf']}")
    json.dump(table, open("cs2_results.json", "w"), indent=1)

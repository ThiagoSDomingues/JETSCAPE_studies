"""c_s^2 from CMS HEPData (Fig. 3) under different covariance assumptions.
Fit range x > 1.14 (9 points), knee parameters fixed (two choices)."""
import json
import numpy as np
from load_hep import load_cms_hep
from cs2_impact import gls, rbf

h = load_cms_hep()
R = json.load(open("hep_test_results.json"))
q_rbf = R["HEPData values (44 pts)"]["rbf"]["qhat"]
q_m52 = R["HEPData values (44 pts)"]["m52"]["qhat"]
m = h["x"] > 1.14
x, y, stat, sys = h["x"][m], h["y"][m], h["stat"][m].copy(), h["sys"][m]
quantum = np.minimum(h["quantum"][m], 1e-4)
rnd2 = quantum ** 2 / 12
glitch = stat == 0
stat_fixed = stat.copy()
stat_fixed[glitch] = np.interp(x[glitch], x[~glitch], stat[~glitch])   # interpolate the stat = 0 entry
print("points:", len(x), " stat=0 at x =", x[glitch], "-> interpolated", stat_fixed[glitch])

KNEES = {"drawn (1.121, 0.0187)": (1.1209, 0.0187), "c241 (1.1245, 0.022)": (1.1245, 0.0220)}
n = len(x); I = np.eye(n)


def build(st, q):
    U = np.diag(st ** 2 + rnd2)                        # stat + rounding, uncorrelated
    S = np.diag(sys)
    out = {
        "stat only (diag)": U,
        "total (diag)": U + S @ S,
        "stat + q sys (diag, inferred unc.)": U + q ** 2 * S @ S,
        "stat unc + sys fully corr. (standard)": U + S @ np.ones((n, n)) @ S,
    }
    for lab, rho in (("full", np.ones((n, n))), ("RBF 0.05", rbf(x, 0.05)), ("RBF 0.1", rbf(x, 0.1))):
        out[f"stat + q sys unc + (1-q^2) sys {lab}"] = U + S @ (q ** 2 * I + (1 - q ** 2) * rho) @ S
    return out


results = {}
for kn, (nk, sk) in KNEES.items():
    for stlab, st in (("stat as published", stat), ("stat=0 entry interpolated", stat_fixed)):
        for qlab, q in (("q_rbf", q_rbf), ("q_m52", q_m52)):
            if stlab == "stat as published" and qlab == "q_m52":
                continue
            key = f"{kn} | {stlab} | {qlab}={q:.3f}"
            results[key] = {}
            print(f"\n{key}")
            base = None
            for lab, S in build(st, q).items():
                c, sig, chi2, ndf = gls(x, y, S, nk, sk)
                if lab == "total (diag)":
                    base = (c, sig)
                results[key][lab] = dict(c=c, sig=sig, chi2=chi2, ndf=ndf)
            for lab, v in results[key].items():
                print(f"   {lab:42s} c = {v['c']:.4f} +- {v['sig']:.4f}   "
                      f"shift/sig_tot = {(v['c']-base[0])/base[1]:+6.2f}   chi2/ndf = {v['chi2']:.1f}/{v['ndf']}")
json.dump(results, open("hep_cs2_results.json", "w"), indent=1)

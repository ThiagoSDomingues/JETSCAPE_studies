"""Direct test with CMS HEPData: is the point-to-point scatter explained by the
published statistical errors (+ rounding), or is part of the systematic uncorrelated?

GP model in y = ln(<pT>/<pT>0):
  K_y = K_lin + K_smooth(A, L) + diag(u_i^2) + q^2 diag(sys_i^2)
  u_i^2 = stat_i^2 + (1e-5)^2/12 [stat rounding] + rnd_i^2 [central-value rounding]
q = 0 means: uncorrelated = statistical only. q is fitted (profile likelihood).
Also the previous parametrization r^2 sigma_tot^2 for comparison.
"""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
from load_hep import load_cms_hep
from gp_rhat import k_lin, k_rbf, k_m52, infer_r

KER = {"rbf": k_rbf, "m52": k_m52}


def nlml(lA, lL, q, x, y, u2, s2, kern):
    K = k_lin(x) + KER[kern](x, np.exp(lA), np.exp(lL)) + np.diag(u2 + q ** 2 * s2) + 1e-16 * np.eye(len(x))
    try:
        cf = cho_factor(K, lower=True)
    except np.linalg.LinAlgError:
        return 1e10
    return 0.5 * y @ cho_solve(cf, y) + np.log(np.diag(cf[0])).sum()


def best_AL(q, x, y, u2, s2, kern, Lmin):
    span = x.max() - x.min(); best = None
    for lA0 in (np.log(1e-3), np.log(1e-2)):
        for lL0 in (np.log(2 * Lmin), np.log(span / 4), np.log(span)):
            r = minimize(lambda p: nlml(p[0], p[1], q, x, y, u2, s2, kern), [lA0, lL0], method="L-BFGS-B",
                         bounds=[(np.log(1e-6), 0.0), (np.log(Lmin), np.log(10 * span))])
            if best is None or r.fun < best.fun:
                best = r
    return best


def profile_q(x, y, u2, s2, kern, Lmin, qgrid):
    prof = np.array([-best_AL(q, x, y, u2, s2, kern, Lmin).fun for q in qgrid])
    i = int(np.argmax(prof)); pm = prof[i]
    inside = qgrid[prof >= pm - 0.5]
    lr = 2 * (pm - prof[0])                      # 2 Delta lnL between best q and q = 0
    b = best_AL(qgrid[i], x, y, u2, s2, kern, Lmin)
    return dict(qhat=float(qgrid[i]), lo=float(inside.min()), hi=float(inside.max()), two_dlnL_vs_q0=float(lr),
                A=float(np.exp(b.x[0])), L=float(np.exp(b.x[1])), profile_q=qgrid.tolist(), profile=(prof - pm).tolist())


if __name__ == "__main__":
    h = load_cms_hep()
    quantum = np.minimum(h["quantum"], 1e-4)           # trailing zeros are dropped in the CSV
    rnd_hep = quantum / np.sqrt(12)
    stat_var = h["stat"] ** 2 + (1e-5) ** 2 / 12
    fig = np.loadtxt("cms_fig3.txt")
    out = {}
    cases = {}
    # (a) HEPData central values (with rounding noise), all 44 points
    cases["HEPData values (44 pts)"] = (h["x"], h["y"], stat_var + rnd_hep ** 2, h["sys"])
    # (b) figure central values (unrounded, extraction precision ~0.3e-5) with HEPData errors, 39 pts
    idx = np.array([np.argmin(abs(h["x"] - xf)) for xf in fig[:, 0]])
    cases["figure values (39 pts)"] = (h["x"][idx], fig[:, 1], stat_var[idx] + (0.3e-5) ** 2, h["sys"][idx])
    qgrid = np.r_[0.0, np.linspace(0.005, 0.6, 120)]
    for name, (x, yv, u2abs, sys) in cases.items():
        y = np.log(yv); u2 = u2abs / yv ** 2; s2 = (sys / yv) ** 2
        Lmin = 1.5 * np.median(np.diff(np.sort(x)))
        out[name] = {}
        for kern in ("rbf", "m52"):
            res = profile_q(x, y, u2, s2, kern, Lmin, qgrid)
            out[name][kern] = res
            print(f"{name:24s} {kern}: q_hat = {res['qhat']:.3f} [{res['lo']:.3f},{res['hi']:.3f}]  "
                  f"2*dlnL(q_hat vs q=0) = {res['two_dlnL_vs_q0']:.1f}  L = {res['L']:.3f}", flush=True)
        # old parametrization r^2 sigma_tot^2 (no knowledge of stat)
        stot = np.sqrt(sys ** 2 + h["stat"][:len(x)] ** 0 * 0 + u2abs) / yv
        rr = infer_r(x, y, stot, "rbf")
        out[name]["r_tot"] = rr
        print(f"{name:24s} r^2 sigma_tot^2 param.: r_hat = {rr['rhat']:.3f} [{rr['lo']:.3f},{rr['hi']:.3f}]", flush=True)
        # per-point comparison: inferred uncorrelated noise vs published stat
        q = out[name]["rbf"]["qhat"]
        unc_inferred = np.sqrt(u2abs + q ** 2 * sys ** 2)
        out[name]["per_point"] = dict(x=x.tolist(), stat=np.sqrt(u2abs).tolist(), unc=unc_inferred.tolist(), sys=sys.tolist())
    json.dump(out, open("hep_test_results.json", "w"))

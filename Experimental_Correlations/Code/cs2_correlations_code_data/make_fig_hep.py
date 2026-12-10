import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from gp_rhat import k_lin, k_rbf
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#222222"
R = json.load(open("hep_test_results.json")); fig_ = np.loadtxt("cms_fig3.txt")
name = "figure values (39 pts)"; r = R[name]["rbf"]; pp = R[name]["per_point"]
x = np.array(pp["x"]); stat = np.array(pp["stat"]); sys = np.array(pp["sys"]); yv = fig_[:, 1]; y = np.log(yv)
q = r["qhat"]; u2 = (stat**2 + q**2 * sys**2) / yv**2
K = k_lin(x) + k_rbf(x, r["A"], r["L"]); g = K @ np.linalg.solve(K + np.diag(u2), y)
res = np.abs((y - g) * yv)
f, ax = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
a = ax[0]
a.semilogy(x, sys, "-", color=GRAY, lw=1.5, label="published sys. ($\\sigma_{\\rm sys}$)")
a.semilogy(x, np.sqrt(stat**2 + q**2 * sys**2), "-", color=ORANGE, lw=2, label=f"inferred uncorrelated: $\\sqrt{{\\sigma_{{\\rm stat}}^2+q^2\\sigma_{{\\rm sys}}^2}}$, q={q:.2f}")
a.semilogy(x, stat, "s", color=BLUE, ms=4, label="published stat. (+ rounding of the stat column)")
a.semilogy(x, np.maximum(res, 1e-7), "o", mfc="white", color=INK, ms=4.5, label="|data − GP smooth part|")
a.axvline(1.14, color=GRAY, ls=":", lw=1); a.text(1.145, 3e-3, "c$_s^2$ fit range", fontsize=8, color="#555555")
a.annotate("stat = 0 in HEPData", (1.1545, 4.2e-6), xytext=(1.17, 1.3e-6), fontsize=8, arrowprops=dict(arrowstyle="->", color=GRAY))
a.set_ylim(5e-7, 4e-2); a.set_xlabel("$N_{\\rm ch}/N_{\\rm ch}^0$"); a.set_ylabel("absolute size in $\\langle p_T\\rangle/\\langle p_T\\rangle^0$")
a.set_title("CMS (HEPData + unrounded figure values): scatter exceeds the statistical error", fontsize=9.5)
a.legend(frameon=False, fontsize=7.8, loc="upper left", bbox_to_anchor=(0.0, 0.99), ncol=2)
b = ax[1]
for nm, col, ls in (("HEPData values (44 pts)", BLUE, "-"), ("figure values (39 pts)", ORANGE, "--")):
    rr = R[nm]["rbf"]; b.plot(rr["profile_q"], rr["profile"], ls, color=col, lw=2, label=nm)
b.axhline(-0.5, color=GRAY, lw=0.8, ls=":"); b.set_ylim(-60, 2); b.set_xlim(0, 0.4)
b.set_xlabel("q  (uncorrelated fraction of the systematic error)"); b.set_ylabel("profile $\\Delta\\ln L$")
b.set_title("q = 0 (uncorrelated = statistical only) is excluded", fontsize=9.5)
b.legend(frameon=False, fontsize=8)
f.tight_layout(); f.savefig("figs/fig5_hep_stat_test.png", bbox_inches="tight", dpi=200)

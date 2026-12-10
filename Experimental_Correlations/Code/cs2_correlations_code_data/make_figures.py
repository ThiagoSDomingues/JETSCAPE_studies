"""Figures for the c_s^2 correlation study."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gp_rhat import load_sets, k_lin, k_rbf

plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": "#222222",
                     "xtick.color": "#555555", "ytick.color": "#555555", "figure.dpi": 150})
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, INK = "#9c9c9c", "#222222"

sets = load_sets()
rh = json.load(open("rhat_results.json"))
cs = json.load(open("cs2_results.json"))
scan = json.load(open("range_scan.json"))
PUB_STAT = {"CMS": 0.002, "ALICE I": 0.0007, "ALICE II": 0.0018, "ALICE III": 0.0006, "ALICE V": 0.0013,
            "ALICE VI": 0.0025, "ALICE VII": 0.0024, "ALICE VIII": 0.0023, "ALICE IX": 0.0028}

# ---------- Fig 1: data, GP smooth fit, normalized residuals ----------
show = ["CMS", "ALICE II", "ALICE IX"]
fig, ax = plt.subplots(2, 3, figsize=(12.5, 6.2), gridspec_kw={"height_ratios": [1.5, 1]})
for j, name in enumerate(show):
    d = sets[name]; x = d["x"]; y = np.log(d["y"]); s = d["s"] / d["y"]
    info = rh[name]["rbf"]
    K = k_lin(x) + k_rbf(x, info["A"], info["L"])
    Ky = K + info["rhat"] ** 2 * np.diag(s ** 2)
    g = K @ np.linalg.solve(Ky, y)
    a = ax[0, j]
    a.errorbar(x, d["y"], d["s"], fmt="o", ms=3.2, color=BLUE, ecolor="#84b9f3", elinewidth=1.2,
               label="data, published total error")
    a.plot(x, np.exp(g), color=INK, lw=1.4, label="GP smooth part")
    a.axhline(1, color="#dddddd", lw=0.8, zorder=0)
    a.set_title(f"{name}:  $\\hat r$ = {info['rhat']:.2f}  (unc. share of variance {100*info['rhat']**2:.1f}%)", fontsize=9.5)
    a.set_xlabel("$N_{\\rm ch}/N_{\\rm ch}^0$" if name == "CMS" else "$\\langle dN_{\\rm ch}/d\\eta\\rangle$ norm.")
    if j == 0:
        a.set_ylabel("$\\langle p_T\\rangle/\\langle p_T\\rangle^0$")
        a.legend(frameon=False, fontsize=8, loc="upper left")
    b = ax[1, j]
    pull_tot = (y - g) / s
    b.axhspan(-1, 1, color="#eeeeee", zorder=0)
    b.axhline(0, color=GRAY, lw=0.8)
    b.plot(x, pull_tot, "o", ms=3.2, color=BLUE)
    b.set_ylim(-1.3, 1.3)
    b.set_xlabel(a.get_xlabel())
    if j == 0:
        b.set_ylabel("(data − smooth) / $\\sigma_{\\rm tot}$")
    b.text(0.02, 0.06, f"rms = {np.sqrt(np.mean(pull_tot**2)):.2f}  (would be ≈1 if errors were uncorrelated)",
           transform=b.transAxes, fontsize=8, color="#555555")
fig.suptitle("The points scatter far less than their error bars: most of each bar is correlated", y=0.995)
fig.tight_layout()
fig.savefig("figs/fig1_data_gp_residuals.png", bbox_inches="tight", dpi=200)
plt.close(fig)

# ---------- Fig 2: validation against published statistical uncertainty ----------
names = list(PUB_STAT)
fig, ax = plt.subplots(figsize=(5.2, 4.6))
pub = np.array([PUB_STAT[n] for n in names])
key = lambda n: ("drawn" if n == "CMS" else "pub") + "|rhat|unc_only"
ours = np.array([cs[n]["fits"][key(n)]["sig"] for n in names])
lo = np.array([cs[n]["fits"][key(n).replace("|rhat|", "|lo|")]["sig"] for n in names])
hi = np.array([cs[n]["fits"][key(n).replace("|rhat|", "|hi|")]["sig"] for n in names])
lim = [0, 0.0036]
ax.plot(lim, lim, color=GRAY, lw=1, ls="--", zorder=0)
ax.fill_between(lim, [0.7 * v for v in lim], [1.3 * v for v in lim], color="#f2f2f2", zorder=0)
for n, p, o, l, h in zip(names, pub, ours, lo, hi):
    c, mk = (ORANGE, "s") if n == "CMS" else (BLUE, "o")
    ax.errorbar(p, o, yerr=[[o - min(l, h)], [max(l, h) - o]], fmt=mk, color=c, ms=6, elinewidth=1)
    offs = {"ALICE VIII": (-30, 4), "ALICE VII": (7, 4), "ALICE III": (-22, 4), "ALICE I": (7, -10)}
    ax.annotate(n.replace("ALICE ", ""), (p, o), textcoords="offset points", xytext=offs.get(n, (6, -3)), fontsize=8, color=INK)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("published stat. uncertainty on $c_s^2$")
ax.set_ylabel("$\\sigma(c_s^2)$ from GP-inferred uncorrelated noise only")
ax.set_title("Validation: GP noise reproduces the published\nstatistical uncertainty (CMS ■, ALICE ●; band ±30%)", fontsize=9.5)
fig.tight_layout()
fig.savefig("figs/fig2_validation_stat.png", bbox_inches="tight", dpi=200)
plt.close(fig)

# ---------- Fig 3: c_s^2 under each covariance, two fit ranges ----------
order = ["CMS", "ALICE I", "ALICE V", "ALICE II", "ALICE VI", "ALICE VII", "ALICE VIII", "ALICE IX", "ALICE III"]
variants = [("diag_tot", "diagonal (published bars)", BLUE, "o"),
            ("corr_full", "$\\hat r$ + fully correlated", ORANGE, "s"),
            ("corr_rbf_0.05", "$\\hat r$ + RBF $\\ell$=0.05", AQUA, "^"),
            ("corr_rbf_0.1", "$\\hat r$ + RBF $\\ell$=0.1", YELLOW, "D")]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
for a, (title, xm_alice, xm_cms) in zip(axes, [("published fit range (ALICE x ≥ 1.00, CMS x > 1.14)", "1.0", "1.14"),
                                                  ("fit range above the dip (ALICE x ≥ 1.08, CMS x > 1.14)", "1.08", "1.14")]):
    for i, n in enumerate(order):
        row = scan[n][xm_cms if n == "CMS" else xm_alice]
        base_c, base_s = row["diag_tot"][0], row["diag_tot"][1]
        for k, (lab, txt, col, mk) in enumerate(variants):
            c, sig, chi2, ndf = row[lab]
            yy = i + (k - 1.5) * 0.17
            a.errorbar((c - base_c) / base_s, yy, xerr=sig / base_s, fmt=mk, color=col, ms=5, elinewidth=1.2,
                       label=txt if i == 0 else None, mfc=col if chi2 / ndf < 3 else "white")
    a.axvline(0, color=GRAY, lw=0.8)
    a.axvspan(-1, 1, color="#f2f2f2", zorder=0)
    a.set_yticks(range(len(order))); a.set_yticklabels(order)
    a.invert_yaxis()
    a.set_xlim(-6, 9)
    a.set_xlabel("($c_s^2$ − $c_s^2$[diagonal]) / σ[diagonal]   (bars: own σ in the same units)")
    a.set_title(title, fontsize=9.5)
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
axes[1].text(0.98, 0.02, "open marker: $\\chi^2$/ndf > 3 (fit function inadequate\nat the precision of the uncorrelated error)",
             transform=axes[1].transAxes, ha="right", va="bottom", fontsize=7.8, color="#555555")
fig.suptitle("Shift of $c_s^2$ when the inferred correlations are used", y=0.995)
fig.tight_layout()
fig.savefig("figs/fig3_cs2_shifts.png", bbox_inches="tight", dpi=200)
plt.close(fig)

# ---------- Fig 4: fit-range scan ----------
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
for a, n in zip(axes, ["CMS", "ALICE II", "ALICE IX"]):
    xs = sorted(scan[n], key=float)
    for lab, txt, col, mk in variants:
        c = [scan[n][x_][lab][0] for x_ in xs]; s_ = [scan[n][x_][lab][1] for x_ in xs]
        off = {"diag_tot": -0.003, "corr_full": -0.001, "corr_rbf_0.05": 0.001, "corr_rbf_0.1": 0.003}[lab]
        a.errorbar(np.array(xs, float) + off, c, s_, fmt=mk + "-", color=col, ms=4, lw=1, elinewidth=1, label=txt)
    a.set_title(n, fontsize=9.5)
    a.set_xlabel("lower edge of fit range")
axes[0].set_ylabel("$c_s^2$")
axes[0].legend(frameon=False, fontsize=7.5)
fig.suptitle("Correlated fits depend on whether the dip below the knee is in the fit range", y=1.0)
fig.tight_layout()
fig.savefig("figs/fig4_fit_range.png", bbox_inches="tight", dpi=200)
plt.close(fig)
print("done")

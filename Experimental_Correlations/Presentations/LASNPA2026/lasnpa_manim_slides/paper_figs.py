"""Paper-style (journal look) figures of the actual results, used as images in the slides.

Same numbers as results_data.json / recovery.json. Each step of a slide that adds data is a separate
PNG of identical size, so the slide can reveal it by cross-fading the images.
usage: python paper_figs.py   -> figs/*.png
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs"); os.makedirs(OUT, exist_ok=True)
RES = json.load(open(os.path.join(HERE, "results_data.json")))
REC = json.load(open(os.path.join(HERE, "recovery.json")))

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 10, "axes.labelsize": 10.5, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 4, "ytick.major.size": 4, "xtick.minor.size": 2, "ytick.minor.size": 2,
    "axes.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 300,
})
RED, GREY, BLUE, ORANGE, INK = "#C0392B", "#9aa3aa", "#2980B9", "#D68910", "#222222"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), facecolor="white")
    plt.close(fig)


def tag(ax, s="ALICE Pb–Pb $\\sqrt{s_{NN}}=2.76$ TeV", loc=(0.03, 0.95)):
    ax.text(*loc, s, transform=ax.transAxes, ha="left", va="top", fontsize=8.5)


# ---------------------------------------------------------------- slide 10: recovery (pseudo-data)
def recovery():
    rs = np.array(REC["rs"])
    fig, ax = plt.subplots(figsize=(3.5, 2.75), constrained_layout=True)
    ax.plot([0, 1.1], [0, 1.1], ls="--", lw=0.8, color="0.5", zorder=0)
    for (nm, q), c, m, off in zip(REC["curves"].items(), [BLUE, RED, ORANGE], ["o", "s", "^"], [-0.012, 0, 0.012]):
        q = np.array(q)
        ax.errorbar(rs + off, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt=m, ms=3.6, color=c,
                    elinewidth=0.9, capsize=1.8, label=nm.replace("(normalization)", "").strip())
    ax.set(xlim=(0, 1.1), ylim=(0, 1.2), xlabel=r"true $r$", ylabel=r"inferred $r$")
    ax.legend(loc="upper left", title=r"correlated part:", title_fontsize=8.5, handletextpad=0.3)
    ax.text(0.97, 0.04, "pseudo-data, 30 points\nmedian and 68% of 150 sets", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, color="0.35")
    save(fig, "rec")


# ---------------------------------------------------------------- slide 11: ALICE residuals and r
LAB = {"dET_deta": r"$dE_T/d\eta$", "mean_pT_pion": r"$\langle p_T\rangle_{\pi}$",
       "pT_fluct": r"$\delta p_T/\langle p_T\rangle$", "v22": r"$v_2\{2\}$"}


def residuals():
    fig, axs = plt.subplots(2, 2, figsize=(3.9, 2.95), sharex=True, constrained_layout=True)
    for ax, o in zip(axs.flat, LAB):
        R = RES["resid"][o]; c = np.array(R["c"]); res = np.array(R["res"]); s = np.array(R["s"])
        ax.fill_between(c, -s, s, color=GREY, alpha=0.35, lw=0, step=None, label=r"quoted $\pm\sigma_{\rm tot}$")
        ax.axhline(0, color="0.4", lw=0.6, ls="--")
        ax.plot(c, res, "o", ms=2.8, color=INK, label="data $-$ smooth fit")
        lim = np.ceil(s.max() * 1.25)
        ax.set_ylim(-lim, lim); ax.set_xlim(0, 70)
        ax.text(0.04, 0.92, LAB[o], transform=ax.transAxes, va="top", fontsize=9.5)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    for ax in axs[1]: ax.set_xlabel(r"centrality (%)")
    for ax in axs[:, 0]: ax.set_ylabel(r"residual (%)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, fontsize=8, handlelength=1.2)
    save(fig, "s11_resid")


GL = {"yields": "yields", "mean_pT": r"$\langle p_T\rangle$", "fluct": r"$p_T$ fluct.", "flows": r"flows $v_n$"}


def rforest():
    fig, ax = plt.subplots(figsize=(3.2, 2.75), constrained_layout=True)
    gs = list(RES["rgroups"])
    for j, g in enumerate(gs):
        q = RES["rgroups"][g]; y = len(gs) - 1 - j
        ax.plot(q["i95"], [y, y], color=RED, lw=1.0)
        ax.plot(q["i68"], [y, y], color=RED, lw=3.2, solid_capstyle="butt")
        ax.plot(q["best"], y, "o", ms=4.5, color=RED, mec="white", mew=0.6)
        ax.text(q["best"], y + 0.22, f"{round(round(q['best'], 3), 2):.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.axvline(1, color="0.4", ls="--", lw=0.8)
    ax.text(0.93, 1.6, "independent\nerrors", ha="right", va="center", fontsize=8, color="0.35")
    ax.set_xscale("log"); ax.set_xlim(0.015, 1.6); ax.set_ylim(-0.6, len(gs) - 0.3)
    ax.set_yticks(range(len(gs))[::-1], [GL[g] for g in gs]); ax.tick_params(axis="y", which="both", length=0)
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([0.03, 0.1, 0.3, 1], ["0.03", "0.1", "0.3", "1"])
    ax.set_xlabel(r"$r=\sigma_{\rm unc}/\sigma_{\rm tot}$")
    ax.text(0.03, 0.03, "best fit, 68% and 95%", transform=ax.transAxes, fontsize=7.5, color="0.35")
    save(fig, "s11_r")


# ---------------------------------------------------------------- slide 12: eta/s and T_sw
def bayes():
    Tg = np.array(RES["T"]); E = RES["eta"]; H = RES["Tsw"]; ed = np.array(H["edges"])
    for stage in (0, 1):
        fig, ax = plt.subplots(figsize=(3.4, 2.4), constrained_layout=True)
        ax.fill_between(Tg, E["A"]["lo"], E["A"]["hi"], color=GREY, alpha=0.45, lw=0, label="no correlations (standard)")
        if stage:
            ax.plot(Tg, E["D_rbf05"]["lo"], color=RED, lw=1.4, label="measured correlations")
            ax.plot(Tg, E["D_rbf05"]["hi"], color=RED, lw=1.4)
        else:  # invisible placeholder so the legend box has the same size
            ax.plot([], [], color="none", label=" ")
        ax.set(xlim=(0.12, 0.35), ylim=(0, 0.42), xlabel=r"$T$ (GeV)", ylabel=r"$\eta/s$")
        ax.legend(loc="upper left", fontsize=8, title="90% credible bands", title_fontsize=7.5, alignment="left")
        save(fig, f"s12_eta{stage}")

        fig, ax = plt.subplots(figsize=(3.4, 2.4), constrained_layout=True)
        w = ed[1] - ed[0]
        hA = np.array(H["A"]["h"]); hD = np.array(H["D_rbf05"]["h"])
        ax.stairs(hA, ed, fill=True, color=GREY, alpha=0.55, label="no correlations (standard)")
        if stage:
            ax.stairs(hD, ed, color=RED, lw=1.4, label="measured correlations")
        else:
            ax.plot([], [], color="none", label=" ")
        top = max(hA.max(), hD.max()) * 1.35
        ax.set(xlim=(ed[0], ed[-1]), ylim=(0, top), xlabel=r"$T_{\rm sw}$ (GeV)", ylabel="posterior density")
        ax.set_yticklabels([])
        ax.legend(loc="upper right", fontsize=8)
        save(fig, f"s12_tsw{stage}")


def extreme():
    """Backup: the extreme example, static (vector PDF)."""
    E = json.load(open(os.path.join(HERE, "anim_data.json")))["extreme"]
    x = np.array(E["x"]); d = np.array(E["data"]); sg = np.array(E["sig"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.5), constrained_layout=True)
    a1.errorbar(x, d, sg, fmt="o", ms=3, color=INK, capsize=1.8, elinewidth=0.9, label="data (8% errors)")
    a1.plot(E["xf"], E["Af"], color=BLUE, lw=1.4, label=r"model A: right shape, $-2.3\sigma$")
    a1.plot(E["xf"], E["Bf"], color=ORANGE, lw=1.4, label="model B: wrong shape")
    a1.set(xlabel="bin", ylabel="observable", xlim=(0.4, 12.6))
    a1.legend(loc="upper right", fontsize=7.5)
    rho = np.array(E["rho"])
    a2.plot(rho, np.clip(E["ZA"], 0, None), color=BLUE, lw=1.5, label="A")
    a2.plot(rho, np.clip(E["ZB"], 0, None), color=ORANGE, lw=1.5, label="B")
    a2.axhline(5, color="0.4", ls="--", lw=0.8); a2.text(0.02, 5.25, r"$5\sigma$", fontsize=8, color="0.35")
    a2.axhline(0, color="0.6", lw=0.5)
    a2.set(xlabel=r"correlated share $\rho$", ylabel=r"exclusion ($\sigma$)", xlim=(0, 0.95), ylim=(0, 9))
    a2.legend(loc="upper center", fontsize=8, ncol=2)
    fig.savefig(os.path.join(OUT, "ext_backup.pdf")); plt.close(fig)


if __name__ == "__main__":
    recovery(); residuals(); rforest(); bayes(); extreme()
    print(sorted(os.listdir(OUT)))

"""LASNPA 2026 talk as manim-slides.

Render: manim-slides render -qm talk.py S01Title S02Motivation ... (see build.sh)
All plotted numbers come from anim_data.json, recovery.json, results_data.json.
"""
import json, os
import numpy as np
from manim import *
from manim_slides import Slide

config.background_color = WHITE
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "anim_data.json")))
REC = json.load(open(os.path.join(HERE, "recovery.json")))
RES = json.load(open(os.path.join(HERE, "results_data.json")))

FONT = "Inter"
RED_H = ManimColor("#C0392B")
BLUE_C = ManimColor("#2980B9")
RED_C = ManimColor("#C0392B")
GREY_C = ManimColor("#BDC3C7")
INK = ManimColor("#222222")
MUTE = ManimColor("#7a7a7a")
GREEN_C = ManimColor("#1A7A1A")
ORANGE_C = ManimColor("#D68910")
VIOLET_C = ManimColor("#6250d6")
AQUA_C = ManimColor("#1baf7a")
PANEL = ManimColor("#F4F6F8")
TOTAL = 14
FW, FH = config.frame_width, config.frame_height


def T(s, size=24, color=INK, weight=NORMAL):
    return Text(s, font=FONT, font_size=size, color=color, weight=weight)


def M(s, size=34, color=INK):
    return MathTex(s, font_size=size, color=color)


def smooth(t):
    return t * t * (3 - 2 * t)


def bullets(lines, size=24, buff=0.32, width=12.4):
    rows = []
    for s in lines:
        t = T(s, size)
        if width is not None and t.width > width:
            t.scale_to_fit_width(width)
        d = Dot(radius=0.055, color=BLUE_C)
        d.next_to(t, LEFT, buff=0.2).align_to(t, UP).shift(DOWN * 0.11)
        rows.append(VGroup(d, t))
    g = VGroup(*rows).arrange(DOWN, aligned_edge=LEFT, buff=buff)
    if width is not None and g.width > width:
        g.scale_to_fit_width(width)
    return g


def callout(text, size=24, color=BLUE_C, width=12.6):
    t = T(text, size, INK)
    if width is not None and t.width > width:
        t.scale_to_fit_width(width)
    box = RoundedRectangle(corner_radius=0.12, width=t.width + 0.6, height=t.height + 0.4,
                           fill_color=color, fill_opacity=0.10, stroke_color=color, stroke_width=2)
    t.move_to(box)
    return VGroup(box, t)


def plain_axes(xr, yr, xl, yl, **kw):
    return Axes(x_range=xr, y_range=yr, x_length=xl, y_length=yl, tips=False,
                axis_config=dict(color=MUTE, stroke_width=2, include_ticks=False), **kw)


def errbar(ax, x, y, s, color=INK, w=0.1, sw=3):
    return VGroup(Line(ax.c2p(x, y - s), ax.c2p(x, y + s), color=color, stroke_width=sw),
                  Line(ax.c2p(x - w, y - s), ax.c2p(x + w, y - s), color=color, stroke_width=sw),
                  Line(ax.c2p(x - w, y + s), ax.c2p(x + w, y + s), color=color, stroke_width=sw),
                  Dot(ax.c2p(x, y), radius=0.06, color=color))


def polyline(ax, xs, ys, color, width=4, opacity=1.0, smooth_=False):
    pts = [ax.c2p(a, b) for a, b in zip(xs, ys)]
    v = VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity)
    return v.set_points_smoothly(pts) if smooth_ else v.set_points_as_corners(pts)


def band(ax, xs, lo, hi, color, opacity=0.25):
    pts = [ax.c2p(a, b) for a, b in zip(xs, hi)] + [ax.c2p(a, b) for a, b in zip(xs[::-1], lo[::-1])]
    return Polygon(*pts, stroke_width=0, fill_color=color, fill_opacity=opacity)


class Talk(Slide):
    """Common header (red bar + title), progress line, footer and slide number."""
    skip_reversing = True       # backward navigation jumps instead of playing reversed videos

    def next_slide(self, *args, **kwargs):
        if self.mobjects:            # let the last animation settle so its final frame is complete
            self.wait(0.15)
        super().next_slide(*args, **kwargs)

    def tear_down(self):
        self.wait(0.15)
        super().tear_down()

    def head(self, title, k):
        bar = Rectangle(width=FW + 0.2, height=0.9, fill_color=RED_H, fill_opacity=1, stroke_width=0).to_edge(UP, buff=0)
        t = T(title, 30, WHITE, MEDIUM)
        if t.width > FW - 1.0:
            t.scale_to_fit_width(FW - 1.0)
        t.move_to(bar).to_edge(LEFT, buff=0.45)
        y = bar.get_bottom()[1]
        prog = Line([-FW / 2, y, 0], [-FW / 2 + FW * k / TOTAL, y, 0], color=BLUE_C, stroke_width=6)
        foot = T("LASNPA 2026  ·  T. S. Domingues, N. Moraes, M. Luzum  ·  USP", 13, MUTE).to_corner(DL, buff=0.18)
        num = T(f"{k} / {TOTAL}", 13, MUTE).to_corner(DR, buff=0.18)
        return VGroup(bar, t, prog, foot, num)

    def cite(self, text, size=12):
        """Reference line at the bottom right, next to the slide number (fades out with the slide)."""
        t = T(text, size, MUTE)
        if t.width > 7.1:
            t.scale_to_fit_width(7.1)
        t.to_corner(DR, buff=0.18).shift(LEFT * 0.95)
        return t

    def wip(self):
        """'work in progress' tag under the header, top right."""
        t = T("this work · in progress", 16, RED_H, BOLD)
        box = RoundedRectangle(corner_radius=0.16, width=t.width + 0.4, height=t.height + 0.22, fill_color=WHITE,
                               fill_opacity=1, stroke_width=0)
        t.move_to(box)
        return VGroup(box, t).move_to([FW / 2 - 0.3 - box.width / 2, FH / 2 - 0.45, 0])

    def img(self, name, height):
        return ImageMobject(os.path.join(HERE, "figs", name + ".png")).scale_to_fit_height(height)

    def new(self, title, k, notes="", first=False):
        """Start a new slide: fade out the previous content, show the new header."""
        if not first:
            self.next_slide(notes=notes)
            for m in self.mobjects:
                m.clear_updaters()
            old = [m for m in self.mobjects]
            h = self.head(title, k)
            self.play(*[FadeOut(m) for m in old], FadeIn(h), run_time=0.5)
        else:
            self.next_slide(notes=notes)
            h = self.head(title, k)
            self.play(FadeIn(h), run_time=0.4)
        return h


# =====================================================================
class S01Title(Talk):
    def construct(self):
        self.next_slide(notes="Good morning. I'm Thiago Domingues from USP; work with Nara Moraes and Matthew Luzum. "
                              "The question behind the title: how correlated are the data?")
        top = Rectangle(width=FW + 0.2, height=0.14, fill_color=RED_H, fill_opacity=1, stroke_width=0).to_edge(UP, buff=0)
        t1 = T("The Effect of Correlated Experimental Uncertainties", 40, RED_H, BOLD)
        t2 = T("on Bayesian Inference of Quark–Gluon Plasma Properties", 40, RED_H, BOLD)
        sub = T("How correlated are the data?", 30, MUTE)
        auth = MarkupText('<b>Thiago S. Domingues</b>, Nara Moraes, Matthew Luzum', font=FONT, font_size=26, color=INK)
        inst = T("Instituto de Física, Universidade de São Paulo", 20, MUTE)
        conf = T("LASNPA 2026  ·  IPEN, São Paulo  ·  December 2026", 20, MUTE)
        g = VGroup(t1, t2).arrange(DOWN, buff=0.18)
        g.scale_to_fit_width(min(g.width, FW - 1.2))
        allg = VGroup(g, sub, auth, inst, conf).arrange(DOWN, buff=0.32)
        sub.shift(DOWN * 0.05); auth.shift(DOWN * 0.35); inst.shift(DOWN * 0.3); conf.shift(DOWN * 0.45)
        allg.move_to(UP * 0.6)
        # decorative data: points that move together (a correlated shift)
        ax = plain_axes([0, 13, 1], [0, 1, 1], 9, 1.0).move_to(DOWN * 3.05)
        ax.set_opacity(0)
        xs = np.arange(1, 13); ys = 0.45 + 0.25 * np.exp(-xs / 6)
        pts = VGroup(*[errbar(ax, a, b, 0.13, GREY_C, 0.08, 2) for a, b in zip(xs, ys)])
        self.play(FadeIn(top), Write(t1), Write(t2), run_time=1.2)
        self.play(FadeIn(sub, shift=UP * 0.1), FadeIn(auth), FadeIn(inst), FadeIn(conf), FadeIn(pts), run_time=0.8)
        self.next_slide(loop=True)
        self.play(pts.animate.shift(UP * 0.12), run_time=1.0, rate_func=smooth)
        self.play(pts.animate.shift(DOWN * 0.24), run_time=1.6, rate_func=smooth)
        self.play(pts.animate.shift(UP * 0.12), run_time=1.0, rate_func=smooth)


# =====================================================================
class S02Motivation(Talk):
    def construct(self):
        # ---------------- slide 2: collision ----------------
        self.new("Hot nuclear matter: what can we measure?", 2, first=True,
                 notes="Colliding heavy nuclei at RHIC and the LHC creates the quark-gluon plasma, matter at ~10^12 K. "
                       "It flows like an almost perfect fluid: how viscous is it? It lives ~10^-23 s; only the final "
                       "particles reach the detector. No first-principles calculation of its dynamics, so we infer "
                       "the properties by comparing a model with data.")
        c0 = np.array([-3.6, -0.45, 0])
        det = Circle(radius=2.75, color=MUTE, stroke_width=3).move_to(c0)
        det.set_stroke(opacity=0.6)
        det_l = T("detector", 18, MUTE).next_to(det, DOWN, buff=0.1)
        rng = np.random.default_rng(2)

        def nucleus(color):
            pts = []
            while len(pts) < 70:
                p = rng.uniform(-1, 1, 2)
                if p @ p < 1: pts.append(p)
            g = VGroup(*[Circle(radius=0.11, fill_color=color, fill_opacity=0.85, stroke_color=WHITE,
                                stroke_width=1).move_to([0.25 * p[0], 0.95 * p[1], 0]) for p in pts])
            return g
        nA = nucleus(BLUE_C).move_to(c0 + LEFT * 2.2)
        nB = nucleus(RED_C).move_to(c0 + RIGHT * 2.2)
        lA = T("Pb", 20, BLUE_C, BOLD).next_to(nA, UP, buff=0.1)
        lB = T("Pb", 20, RED_C, BOLD).next_to(nB, UP, buff=0.1)
        self.play(FadeIn(det), FadeIn(det_l), FadeIn(nA), FadeIn(nB), FadeIn(lA), FadeIn(lB), run_time=0.6)
        self.play(nA.animate.move_to(c0 + LEFT * 0.12), nB.animate.move_to(c0 + RIGHT * 0.12),
                  FadeOut(lA), FadeOut(lB), run_time=1.1, rate_func=rate_functions.ease_in_quad)
        glow = VGroup(*[Circle(radius=r, fill_color=c, fill_opacity=o, stroke_width=0).move_to(c0)
                        for r, c, o in [(0.9, ORANGE_C, 0.25), (0.65, ORANGE_C, 0.45), (0.4, YELLOW, 0.7)]])
        glow.scale(0.3)
        self.play(FadeOut(nA), FadeOut(nB), FadeIn(glow), run_time=0.3)
        qgp = T("quark–gluon plasma", 20, ORANGE_C, BOLD).move_to(c0 + UP * 3.0)
        self.play(glow.animate.scale(4.0), FadeIn(qgp), run_time=1.2)
        ang = rng.uniform(0, 2 * np.pi, 46)
        tracks = VGroup(*[Line(c0, c0 + 2.65 * np.array([np.cos(a), np.sin(a), 0]),
                               color=[BLUE_C, RED_C, GREEN_C, INK][i % 4], stroke_width=2)
                          for i, a in enumerate(ang)])
        self.play(Create(tracks, lag_ratio=0.02), glow.animate.scale(1.3).set_opacity(0.15), run_time=1.4)
        hl = T("hadrons → detector", 18, INK).next_to(det, RIGHT, buff=0.15).shift(DOWN * 1.9)
        self.play(FadeIn(hl), run_time=0.3)
        facts = VGroup(
            VGroup(M(r"\sim 10^{12}\,\mathrm{K}", 34, ORANGE_C), T("hotter than anything else in the lab", 20, MUTE)).arrange(DOWN, aligned_edge=LEFT, buff=0.08),
            VGroup(M(r"\sim 10^{-23}\,\mathrm{s}", 34, ORANGE_C), T("lifetime: we only see the particles at the end", 20, MUTE)).arrange(DOWN, aligned_edge=LEFT, buff=0.08),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        facts.move_to(UP * 1.35).align_to(np.array([0.6, 0, 0]), LEFT)
        self.play(FadeIn(facts, lag_ratio=0.3), run_time=0.8)
        self.next_slide()
        q = T("How viscous is it?", 28, INK, BOLD).next_to(facts, DOWN, buff=0.55, aligned_edge=LEFT)
        nf = bullets(["No first-principles calculation of its dynamics",
                      "→ infer it by comparing a model with data"], 22, width=6.2).next_to(q, DOWN, buff=0.3, aligned_edge=LEFT)
        self.play(FadeIn(q, shift=UP * 0.1), run_time=0.4)
        self.play(FadeIn(nf, lag_ratio=0.4), run_time=0.8)

        # ---------------- slide 3: parameter estimation ----------------
        self.new("Parameter estimation: learning from data", 3,
                 notes="The model predicts the observables for parameters theta; we keep the values for which the "
                       "model is close enough to the data. 'Close enough' is set by the experimental uncertainty: "
                       "what we conclude about the plasma is only as good as our description of the uncertainties.")
        rng = np.random.default_rng(5)
        xs = np.linspace(0.25, 2.2, 8); Ttrue = 0.5
        yt = np.exp(-xs / Ttrue); s = 0.06 * yt + 0.035
        yd = yt + s * rng.standard_normal(8)
        ax = plain_axes([0, 2.4, 0.5], [0, 0.75, 0.25], 6.0, 4.4).move_to(LEFT * 3.3 + DOWN * 0.45)
        xl = T("momentum", 18, MUTE).next_to(ax, DOWN, buff=0.1)
        yl = T("particle yield", 18, MUTE).rotate(PI / 2).next_to(ax, LEFT, buff=0.1)
        pts = VGroup(*[errbar(ax, a, b, e, INK, 0.035) for a, b, e in zip(xs, yd, s)])
        Tg = np.linspace(0.36, 0.7, 200)
        chi = np.array([np.sum((yd - np.exp(-xs / t)) ** 2 / s ** 2) for t in Tg])
        L = np.exp(-0.5 * (chi - chi.min())); L /= L.max()
        th = ValueTracker(0.36)
        xf = np.linspace(0.05, 2.35, 100)
        model = always_redraw(lambda: polyline(ax, xf, np.exp(-xf / th.get_value()), ORANGE_C, 4, smooth_=True))
        axR = plain_axes([0.34, 0.72, 0.1], [0, 1.15, 0.5], 5.0, 3.0).move_to(RIGHT * 3.6 + DOWN * 1.2)
        rl = M(r"\theta\ \text{(model parameter)}", 26, MUTE).next_to(axR, DOWN, buff=0.12)
        pl = T("how likely", 18, MUTE).rotate(PI / 2).next_to(axR, LEFT, buff=0.1)

        def trace():
            v = th.get_value(); k = max(int(np.searchsorted(Tg, v)), 2)
            return polyline(axR, Tg[:k], L[:k], BLUE_C, 4)
        tr = always_redraw(trace)
        dot = always_redraw(lambda: Dot(axR.c2p(th.get_value(), np.interp(th.get_value(), Tg, L)), radius=0.08, color=BLUE_C))
        thl = always_redraw(lambda: VGroup(M(r"\theta =", 32, ORANGE_C),
                                           DecimalNumber(th.get_value(), num_decimal_places=2, color=ORANGE_C, font_size=32)
                                           ).arrange(RIGHT, buff=0.12).move_to(ax.c2p(1.75, 0.66)))
        eq = M(r"P(\theta\mid\text{data})\ \propto\ \exp\!\Big[-\tfrac12\sum_i\frac{(\text{data}_i-\text{model}_i(\theta))^2}{\sigma_i^2}\Big]",
               30).move_to(RIGHT * 3.3 + UP * 2.0)
        if eq.width > 6.0: eq.scale_to_fit_width(6.0)
        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(pts), run_time=0.8)
        ref3 = self.cite("QGP Bayesian analyses: e.g. Bernhard, Moreland, Bass, Nature Phys. 15, 1113 (2019);\n"
                         "JETSCAPE, PRL 126, 242301 (2021); PRC 103, 054904 (2021)")
        self.play(FadeIn(eq), Create(axR), FadeIn(rl), FadeIn(pl), FadeIn(model), FadeIn(thl), FadeIn(ref3), run_time=0.8)
        self.add(tr, dot)
        self.play(th.animate.set_value(0.7), run_time=3.5, rate_func=linear)
        best = Tg[np.argmax(L)]
        tr.clear_updaters()
        full = polyline(axR, Tg, L, BLUE_C, 4)
        self.remove(tr); self.add(full)
        self.play(th.animate.set_value(best), run_time=1.2, rate_func=smooth)
        self.next_slide()
        sig_hl = SurroundingRectangle(eq[0], color=RED_C, buff=0.06).set_stroke(width=0)
        msg = callout("“Close enough” is set by the experimental uncertainty σ", 22, RED_C, width=6.4).move_to(RIGHT * 3.4 + UP * 0.75)
        arr = Arrow(msg.get_top(), eq.get_bottom() + RIGHT * 1.2, color=RED_C, stroke_width=3, buff=0.08,
                    max_tip_length_to_length_ratio=0.2)
        self.play(FadeIn(msg), GrowArrow(arr), run_time=0.7)


# =====================================================================
class S03ErrorBars(Talk):
    def construct(self):
        self.new("What does an error bar tell us?", 4, first=True,
                 notes="Same points, same error bars on both sides; the curves are possible true values. Left: "
                       "independent uncertainties, each point moves on its own. Right: correlated, the points move "
                       "together, the truth is a shifted or tilted version of the measured curve.")
        rng = np.random.default_rng(11)
        x = np.arange(1, 9.0); y0 = 1.0 + 0.06 * x; sig = np.full(8, 0.10)
        rbf = lambda a, b, l: np.exp(-np.subtract.outer(a, b) ** 2 / (2 * l ** 2))
        C_ind = np.diag(sig ** 2); C_cor = np.outer(sig, sig) * (0.92 * rbf(x, x, 5.0) + 0.08 * np.eye(8))
        nd = 7
        draws = {k: [y0 + np.linalg.cholesky(C + 1e-12 * np.eye(8)) @ rng.standard_normal(8) for _ in range(nd)]
                 for k, C in (("ind", C_ind), ("cor", C_cor))}
        P = {}
        for k, title, col, shift in (("ind", "if independent", BLUE_C, LEFT * 3.5), ("cor", "if correlated", RED_C, RIGHT * 3.5)):
            ax = plain_axes([0.3, 8.7, 1], [0.75, 1.85, 0.5], 6.0, 3.6).move_to(shift + UP * 0.15)
            pts = VGroup(*[errbar(ax, a, b, e, INK, 0.12) for a, b, e in zip(x, y0, sig)])
            t = T(title, 26, col, MEDIUM).next_to(ax, UP, buff=0.1)
            P[k] = dict(ax=ax, col=col)
            self.play(Create(ax), FadeIn(pts), FadeIn(t), run_time=0.6)

        def curve(k, yv, op=1.0, w=4):
            ax = P[k]["ax"]; c = P[k]["col"]
            pts = [ax.c2p(a, b) for a, b in zip(x, yv)]
            return VGroup(VMobject(stroke_color=c, stroke_width=w, stroke_opacity=op).set_points_as_corners(pts),
                          VGroup(*[Dot(p, radius=0.055, color=c, fill_opacity=op) for p in pts]))
        cur = {k: curve(k, draws[k][0]) for k in draws}
        self.play(*[FadeIn(c) for c in cur.values()], run_time=0.4)
        self.next_slide(loop=True)
        for d in list(range(1, nd)) + [0]:
            self.play(*[Transform(cur[k], curve(k, draws[k][d])) for k in draws], run_time=0.8, rate_func=smooth)
        self.next_slide()
        ghosts = VGroup(*[curve(k, draws[k][d], 0.25, 2.5) for k in draws for d in range(1, nd)])
        b = bullets(["An error bar says how far each point may be from the truth.",
                     "It does not say whether neighbours are wrong in the same direction."], 24).move_to(DOWN * 2.85)
        self.play(FadeIn(ghosts), run_time=0.6)
        self.play(FadeIn(b, lag_ratio=0.4), run_time=0.8)


# =====================================================================
class S04Extreme(Talk):
    def construct(self):
        self.new("An extreme example: same data, same error bars", 5, first=True,
                 notes="Twelve points with 8% error bars and two models. Model A has the right shape but sits 2.3 sigma "
                       "low everywhere; model B passes through every error bar with a different shape. With independent "
                       "errors, A is excluded at 5.8 sigma and B fits well. Now let the correlated share grow to 0.95: "
                       "A becomes a good fit, B is excluded at 7.8 sigma. A common shift is what correlated errors allow; "
                       "a change of shape is what they forbid. The data were generated from the rho=0.95 covariance; "
                       "the outcome is generic (A rescued in 86% of draws, B excluded >5 sigma in 97%).")
        E = D["extreme"]
        x = np.array(E["x"]); d = np.array(E["data"]); s = np.array(E["sig"])
        xf = np.array(E["xf"]); rho = np.array(E["rho"])
        chi = {"A": np.array(E["chiA"]), "B": np.array(E["chiB"])}
        Z = {"A": np.array(E["ZA"]), "B": np.array(E["ZB"])}
        p = {"A": np.array(E["pA"]), "B": np.array(E["pB"])}
        r = ValueTracker(0.0)
        panels = {}
        for k, title, col, shift, curve in (("A", "Model A: right shape, offset", VIOLET_C, LEFT * 3.5, E["Af"]),
                                            ("B", "Model B: right level, wrong shape", ORANGE_C, RIGHT * 3.5, E["Bf"])):
            ax = plain_axes([0.3, 12.7, 1], [0.6, 3.4, 1], 6.0, 3.3).move_to(shift + UP * 0.55)
            pts = VGroup(*[errbar(ax, a, b, e, INK, 0.16, 2.5) for a, b, e in zip(x, d, s)])
            m = polyline(ax, xf, curve, col, 4.5, smooth_=True)
            t = T(title, 23, col, MEDIUM).next_to(ax, UP, buff=0.1)
            panels[k] = (ax, pts, m, t)
            self.play(Create(ax), FadeIn(pts), Create(m), FadeIn(t), run_time=0.7)

        def verdict(k, shift):
            v = r.get_value()
            c2 = np.interp(v, rho, chi[k]) / len(x); z = np.interp(v, rho, Z[k]); pv = np.interp(v, rho, p[k])
            if pv >= 0.05:
                txt, col = f"good fit   (p = {pv:.2f})", GREEN_C
            elif z < 3:
                txt, col = f"tension   ({z:.1f}σ)", ORANGE_C
            else:
                txt, col = f"excluded at {z:.1f}σ", RED_C
            line1 = VGroup(M(r"\chi^2/\text{point} =", 30), DecimalNumber(c2, num_decimal_places=2, color=INK, font_size=30)).arrange(RIGHT, buff=0.12)
            line2 = T(txt, 26, col, BOLD)
            return VGroup(line1, line2).arrange(DOWN, buff=0.12).move_to(shift + DOWN * 1.95)
        vA = always_redraw(lambda: verdict("A", LEFT * 3.5))
        vB = always_redraw(lambda: verdict("B", RIGHT * 3.5))
        rl = always_redraw(lambda: VGroup(T("correlated share of each error bar:", 22, MUTE),
                                          M(r"\rho =", 32, RED_C),
                                          DecimalNumber(r.get_value(), num_decimal_places=2, color=RED_C, font_size=32)
                                          ).arrange(RIGHT, buff=0.15).move_to(DOWN * 3.15))
        self.play(FadeIn(vA), FadeIn(vB), FadeIn(rl), run_time=0.6)
        self.next_slide()
        self.play(r.animate.set_value(0.95), run_time=4.0, rate_func=smooth)
        self.next_slide()
        for mob in (vA, vB, rl):
            mob.clear_updaters()
        msg = callout("Correlations can turn an exclusion into a good fit — and a good fit into an exclusion.", 24, RED_C, width=12.6)
        msg.move_to(DOWN * 3.15)
        self.play(FadeOut(rl), FadeIn(msg), run_time=0.6)


# =====================================================================
class S05Problem(Talk):
    def construct(self):
        self.new("Where do correlations come from, and what is published?", 6, first=True,
                 notes="Systematics: one source acts on many points (efficiency, normalization). Statistical "
                       "uncertainties in heavy-ion data are not independent either: same events in many bins and "
                       "observables, centrality selection, unfolding. The full information is a covariance matrix; "
                       "experiments publish its diagonal, the error bars. Correlations are usually not published, "
                       "and the standard practice is to set them to zero.")
        sysb = VGroup(T("Systematic uncertainties", 24, BLUE_C, BOLD),
                      bullets(["one source acts on many points:", "efficiency, calibration, normalization"], 21, 0.15)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        stab = VGroup(T("Statistical uncertainties, too", 24, BLUE_C, BOLD),
                      bullets(["the same events enter many bins and observables",
                               "events are selected in centrality", "unfolding mixes neighbouring bins"], 21, 0.15)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        left = VGroup(sysb, stab).arrange(DOWN, aligned_edge=LEFT, buff=0.55).move_to(LEFT * 3.35 + UP * 0.6)
        self.play(FadeIn(sysb, lag_ratio=0.2), run_time=0.7)
        self.next_slide()
        self.play(FadeIn(stab, lag_ratio=0.2), run_time=0.7)
        self.next_slide()
        n = 6; cell = 0.62
        grid = VGroup(*[Square(cell, stroke_color=WHITE, stroke_width=3, fill_opacity=1) for _ in range(n * n)])
        grid.arrange_in_grid(n, n, buff=0).move_to(RIGHT * 3.6 + UP * 0.55)
        labs = VGroup()
        for i in range(n):
            for j in range(n):
                sq = grid[i * n + j]
                if i == j:
                    sq.set_fill(BLUE_C); labs.add(M(r"\sigma_{%d}^2" % (i + 1), 24, WHITE).move_to(sq))
                else:
                    sq.set_fill(GREY_C, opacity=0.55); labs.add(T("?", 22, RED_C, BOLD).move_to(sq))
        cap1 = T("covariance matrix", 22, INK, MEDIUM).next_to(grid, UP, buff=0.15)
        k1 = VGroup(Square(0.25, fill_color=BLUE_C, fill_opacity=1, stroke_width=0), T("error bars: published", 19)).arrange(RIGHT, buff=0.12)
        k2 = VGroup(Square(0.25, fill_color=GREY_C, fill_opacity=0.6, stroke_width=0), T("correlations: usually not published", 19)).arrange(RIGHT, buff=0.12)
        keys = VGroup(k1, k2).arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(grid, DOWN, buff=0.25)
        self.play(FadeIn(grid, lag_ratio=0.01), FadeIn(cap1), run_time=0.8)
        self.play(FadeIn(labs, lag_ratio=0.01), FadeIn(keys), run_time=0.8)
        self.next_slide()
        msg = VGroup(T("Standard practice: set them to zero.", 24, INK, BOLD),
                     T("(a) It matters: the previous example.     (b) Can we learn them from the published data?", 22, RED_C, MEDIUM)
                     ).arrange(DOWN, buff=0.15)
        msg.scale_to_fit_width(min(msg.width, 12.6)).move_to(DOWN * 2.95)
        self.play(FadeIn(msg, lag_ratio=0.3), run_time=0.8)


# =====================================================================
class S06Idea(Talk):
    def construct(self):
        self.new("The idea: smooth physics separates the two parts", 7, first=True,
                 notes="Split the total uncertainty into a correlated and an uncorrelated part. If the physics is "
                       "smooth, the correlated part moves the points together, like a smooth curve; the uncorrelated "
                       "part makes them scatter. Watch r go down: the quoted error band stays the same, the points line "
                       "up on the smooth curve. If points scatter much less than their error bars, most of the "
                       "uncertainty must be correlated.")
        rng = np.random.default_rng(5)
        rbf = lambda a, b, l: np.exp(-np.subtract.outer(a, b) ** 2 / (2 * l ** 2))
        pT = np.linspace(0.3, 3.0, 30); s = 0.05 + 0.02 * pT
        zc = np.linalg.cholesky(rbf(pT, pT, 1.6) + 1e-10 * np.eye(30)) @ rng.standard_normal(30)
        zc = zc / np.max(np.abs(zc)) * 0.85
        zu = rng.standard_normal(30); zu = zu / np.std(zu)
        ax = Axes(x_range=[0.2, 3.1, 0.5], y_range=[-0.21, 0.21, 0.1], x_length=8.2, y_length=4.4, tips=False,
                  axis_config=dict(color=MUTE, stroke_width=2, include_ticks=False)).move_to(LEFT * 2.6 + DOWN * 0.35)
        ax.x_axis.set_opacity(0)
        zero = DashedLine(ax.c2p(0.2, 0), ax.c2p(3.1, 0), color=MUTE, stroke_width=1.5)
        xl = M(r"p_T\ \mathrm{(GeV)}", 28, MUTE).next_to(ax, DOWN, buff=0.1)
        yl = T("deviation from truth", 18, MUTE).rotate(PI / 2).next_to(ax, LEFT, buff=0.1)
        bd = band(ax, pT, -s, s, GREY_C, 0.45)
        r = ValueTracker(0.85)
        cc = always_redraw(lambda: polyline(ax, pT, np.sqrt(1 - r.get_value() ** 2) * s * zc, RED_C, 4, smooth_=True))
        pts = always_redraw(lambda: VGroup(*[Dot(ax.c2p(a, b), radius=0.06, color=INK) for a, b in
                                             zip(pT, np.sqrt(1 - r.get_value() ** 2) * s * zc + r.get_value() * s * zu)]))
        eq = M(r"\Sigma_{\rm tot}=\Sigma_{\rm corr}+\sigma^2_{\rm unc}\,\delta_{ij}", 34).move_to(RIGHT * 4.3 + UP * 2.2)
        rlab = M(r"r=\sigma_{\rm unc}/\sigma_{\rm tot}=", 32).next_to(eq, DOWN, buff=0.4, aligned_edge=LEFT)
        rnum = always_redraw(lambda: DecimalNumber(r.get_value(), num_decimal_places=2, color=RED_C, font_size=32).next_to(rlab, RIGHT, buff=0.1))
        key = VGroup(
            VGroup(Rectangle(width=.42, height=.2, fill_color=GREY_C, fill_opacity=.6, stroke_width=0), T("quoted error bar", 19)).arrange(RIGHT, buff=.15),
            VGroup(Line(ORIGIN, RIGHT * .42, color=RED_C, stroke_width=4), T("correlated part", 19)).arrange(RIGHT, buff=.15),
            VGroup(Dot(radius=.06, color=INK).shift(RIGHT * .15), T("published points", 19)).arrange(RIGHT, buff=.3),
        ).arrange(DOWN, aligned_edge=LEFT, buff=.14).next_to(rlab, DOWN, buff=0.45, aligned_edge=LEFT)
        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(bd), FadeIn(zero), run_time=0.6)
        self.play(FadeIn(eq), FadeIn(rlab), FadeIn(rnum), FadeIn(key), FadeIn(cc), FadeIn(pts), run_time=0.7)
        self.next_slide()
        self.play(r.animate.set_value(0.12), run_time=3.5, rate_func=smooth)
        self.next_slide()
        msg = callout("Points scatter much less\nthan their error bars\n⇒ mostly correlated", 21, RED_C, width=3.9)
        msg.next_to(key, DOWN, buff=0.45, aligned_edge=LEFT)
        if msg.get_right()[0] > FW / 2 - 0.3:
            msg.shift(LEFT * (msg.get_right()[0] - FW / 2 + 0.3))
        self.play(FadeIn(msg), run_time=0.6)


# =====================================================================
class S07GP(Talk):
    def construct(self):
        G = D["gp"]
        pT = np.array(G["pT"]); s = np.array(G["s"]); y = np.array(G["y"]); xs = np.array(G["xs"])
        rg = np.array(G["rgrid"]); d2 = np.array(G["d2"]); fits = np.array(G["fits"]); rb = G["rbest"]
        # ---------------- slide 8: what is a GP ----------------
        self.new("The tool: a Gaussian process", 8, first=True,
                 notes="A Gaussian process is a probability distribution over smooth curves: each draw is a smooth "
                       "function. One knob sets how smooth: the length L. To fit data we say: data = a smooth curve + "
                       "noise of size r times the error bar. The smooth curve absorbs the physics and the correlated "
                       "part; r is the uncorrelated part.")
        ax = Axes(x_range=[0.2, 3.1, 0.5], y_range=[-0.22, 0.22, 0.1], x_length=8.4, y_length=4.4, tips=False,
                  axis_config=dict(color=MUTE, stroke_width=2, include_ticks=False)).move_to(LEFT * 2.4 + DOWN * 0.4)
        ax.x_axis.set_opacity(0)
        zero = DashedLine(ax.c2p(0.2, 0), ax.c2p(3.1, 0), color=MUTE, stroke_width=1.2)
        xl = M(r"p_T\ \mathrm{(GeV)}", 28, MUTE).next_to(ax, DOWN, buff=0.1)
        self.play(Create(ax), FadeIn(zero), FadeIn(xl), run_time=0.5)
        cols = [BLUE_C, VIOLET_C, AQUA_C, ORANGE_C, RED_C, MUTE]
        dr = VGroup(*[polyline(ax, xs, np.array(v), c, 3, smooth_=True) for v, c in zip(G["draws"], cols)])
        t1 = VGroup(T("A probability distribution", 24, INK, MEDIUM), T("over smooth curves", 24, INK, MEDIUM)).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        t1.move_to(RIGHT * 4.4 + UP * 2.1)
        ref8 = self.cite("C. E. Rasmussen, C. K. I. Williams,\nGaussian Processes for Machine Learning (MIT Press, 2006)")
        self.play(FadeIn(t1), Create(dr, lag_ratio=0.25), FadeIn(ref8), run_time=2.2)
        self.next_slide()
        dshort = VGroup(*[polyline(ax, xs, np.array(v), c, 3, smooth_=True) for v, c in zip(G["draws_short"], cols)])
        t2 = VGroup(T("One knob: how smooth", 22, MUTE), M(r"\text{(length } L\text{)}", 26, MUTE)).arrange(RIGHT, buff=0.1).next_to(t1, DOWN, buff=0.35, aligned_edge=LEFT)
        lab_s = T("short L", 20, MUTE).next_to(t2, DOWN, buff=0.2, aligned_edge=LEFT)
        self.play(FadeIn(t2), run_time=0.3)
        self.play(ReplacementTransform(dr, dshort), FadeIn(lab_s), run_time=1.2)
        dr2 = VGroup(*[polyline(ax, xs, np.array(v), c, 3, smooth_=True) for v, c in zip(G["draws"], cols)])
        lab_l = T("long L", 20, MUTE).move_to(lab_s, aligned_edge=LEFT)
        self.play(ReplacementTransform(dshort, dr2), ReplacementTransform(lab_s, lab_l), run_time=1.2)
        self.next_slide()
        bd = band(ax, pT, -s, s, GREY_C, 0.45)
        pts = VGroup(*[Dot(ax.c2p(a, b), radius=0.06, color=INK) for a, b in zip(pT, y)])
        k = int(np.argmin(np.abs(rg - rb)))
        mu = fits[k]
        fitc = polyline(ax, xs, mu, RED_C, 4.5, smooth_=True)
        nb = band(ax, xs, mu - rb * np.interp(xs, pT, s), mu + rb * np.interp(xs, pT, s), RED_C, 0.18)
        t3 = VGroup(T("Fit to data:", 24, INK, MEDIUM),
                    M(r"\text{data}=\text{smooth curve}+r\,\sigma\cdot\text{noise}", 30)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        t3.next_to(lab_l, DOWN, buff=0.5, aligned_edge=LEFT)
        if t3.width > 5.4: t3.scale_to_fit_width(5.4)
        key = VGroup(VGroup(Line(ORIGIN, RIGHT * .42, color=RED_C, stroke_width=4), T("smooth curve: physics + correlated part", 17)).arrange(RIGHT, buff=.12),
                     VGroup(Rectangle(width=.42, height=.2, fill_color=RED_C, fill_opacity=.25, stroke_width=0), M(r"\pm r\sigma:\ \text{uncorrelated part}", 22)).arrange(RIGHT, buff=.12)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        key.scale_to_fit_width(min(key.width, 4.3)).next_to(t3, DOWN, buff=0.35, aligned_edge=LEFT)
        self.play(FadeOut(dr2), FadeIn(bd), FadeIn(pts), run_time=0.7)
        self.play(FadeIn(t3), Create(fitc), FadeIn(nb), FadeIn(key), run_time=1.0)

        # ---------------- slide 9: how the data choose r ----------------
        self.new("How the data choose r", 9,
                 notes="We scan r. Too small: the smooth curve must chase every point, which a smooth curve cannot do: "
                       "penalized. Too large: the model expects scatter that is not there: penalized. The data pick "
                       "r = 0.29 +- 0.03 here, for a true value of 0.25 in this pseudo-data set. This is the marginal "
                       "likelihood of the Gaussian process: fit quality plus a built-in Occam penalty.")
        axL = Axes(x_range=[0.2, 3.1, 0.5], y_range=[-0.22, 0.22, 0.1], x_length=6.6, y_length=4.2, tips=False,
                   axis_config=dict(color=MUTE, stroke_width=2, include_ticks=False)).move_to(LEFT * 3.4 + DOWN * 0.3)
        axL.x_axis.set_opacity(0)
        lr = np.log10(rg)
        YM = 30.0
        axR = Axes(x_range=[lr.min(), lr.max(), 0.5], y_range=[0, YM, 10], x_length=5.4, y_length=3.4, tips=False,
                   axis_config=dict(color=MUTE, stroke_width=2, include_ticks=False)).move_to(RIGHT * 3.7 + DOWN * 0.55)
        ticks = VGroup(*[VGroup(Line(axR.c2p(np.log10(v), 0), axR.c2p(np.log10(v), -0.4), color=MUTE, stroke_width=2),
                                T(f"{v:g}", 16, MUTE).next_to(axR.c2p(np.log10(v), -0.4), DOWN, buff=0.06))
                         for v in (0.05, 0.1, 0.2, 0.5, 1.0)])
        xr = M(r"r=\sigma_{\rm unc}/\sigma_{\rm tot}", 26, MUTE).next_to(ticks, DOWN, buff=0.1)
        yr = T("mismatch (lower = better)", 16, MUTE).rotate(PI / 2).next_to(axR, LEFT, buff=0.12)
        yr2 = VMobject()
        pts = VGroup(*[Dot(axL.c2p(a, b), radius=0.06, color=INK) for a, b in zip(pT, y)])
        zero = DashedLine(axL.c2p(0.2, 0), axL.c2p(3.1, 0), color=MUTE, stroke_width=1.2)
        ix = ValueTracker(0.0)
        sx = np.interp(xs, pT, s)

        def kk():
            return int(np.clip(round(ix.get_value()), 0, len(rg) - 1))
        fit = always_redraw(lambda: polyline(axL, xs, fits[kk()], RED_C, 4, smooth_=True))
        nb = always_redraw(lambda: band(axL, xs, fits[kk()] - rg[kk()] * sx, fits[kk()] + rg[kk()] * sx, RED_C, 0.18))
        cur = always_redraw(lambda: polyline(axR, lr[:kk() + 1] if kk() > 0 else lr[:2], np.minimum(d2[:kk() + 1] if kk() > 0 else d2[:2], YM), BLUE_C, 4))
        dot = always_redraw(lambda: Dot(axR.c2p(lr[kk()], min(d2[kk()], YM)), radius=0.08, color=BLUE_C))
        rv = always_redraw(lambda: VGroup(M("r =", 30, RED_C), DecimalNumber(rg[kk()], num_decimal_places=2, color=RED_C, font_size=30)
                                          ).arrange(RIGHT, buff=0.1).move_to(axL.c2p(0.75, 0.19)))
        ref9 = self.cite("pseudo-data with known r = 0.25 (illustration)")
        self.play(Create(axL), FadeIn(zero), FadeIn(pts), Create(axR), FadeIn(ticks), FadeIn(xr), FadeIn(yr), FadeIn(yr2), FadeIn(ref9), run_time=0.7)
        self.add(nb, fit, cur, dot, rv)
        lo_lab = T("r too small:\ncurve must chase\nevery point", 15, MUTE)
        hi_lab = T("r too large:\nscatter expected,\nnot seen", 15, MUTE)
        lo_lab.next_to(axR, UP, buff=0.2).align_to(axR, LEFT)
        hi_lab.next_to(axR, UP, buff=0.2).align_to(axR, RIGHT)
        self.play(ix.animate.set_value(int(np.argmin(np.abs(rg - 0.08)))), FadeIn(lo_lab), run_time=1.6, rate_func=linear)
        self.play(ix.animate.set_value(len(rg) - 1), run_time=3.0, rate_func=linear)
        self.play(FadeIn(hi_lab), run_time=0.3)
        self.next_slide()
        kb = int(np.argmin(d2))
        self.play(ix.animate.set_value(kb), run_time=1.5, rate_func=smooth)
        for m in (fit, nb, dot, rv):
            m.clear_updaters()
        cur.clear_updaters()
        full = polyline(axR, lr, np.minimum(d2, YM), BLUE_C, 4)
        tl = DashedLine(axR.c2p(np.log10(G["rtrue"]), 0), axR.c2p(np.log10(G["rtrue"]), 18), color=GREEN_C, stroke_width=3)
        tt = T(f"true {G['rtrue']:.2f}", 17, GREEN_C).next_to(tl, UP, buff=0.05).shift(LEFT * 0.35)
        res = VGroup(M(r"\hat r = %.2f\ \ (%.2f\text{--}%.2f)" % (rb, G["r68"][0], G["r68"][1]), 30, BLUE_C))
        res.move_to(axL.get_bottom() + DOWN * 0.45)
        self.play(FadeOut(cur), FadeOut(lo_lab), FadeOut(hi_lab), FadeIn(full), Create(tl), FadeIn(tt), FadeIn(res), run_time=0.8)


# =====================================================================
class S08Proof(Talk):
    def construct(self):
        self.new("Proof of concept: does it work?", 10, first=True,
                 notes="We test where the answer is known: choose a truth and a covariance, sample pseudo-data, fit the "
                       "Gaussian process, compare. Each point is the median over 150 pseudo-experiments. The inferred "
                       "fraction follows the true one for all three forms of the correlated part, without telling the "
                       "method which one was used. Precision 0.02 to 0.15 from a single 30-point data set; small upward "
                       "bias when the correlation length is comparable to the bin spacing.")
        steps = ["choose truth\n+ covariance", "sample\npseudo-data", "fit Gaussian\nprocess", "compare r\nwith the input"]
        boxes = VGroup(*[VGroup(RoundedRectangle(corner_radius=0.12, width=2.55, height=1.05, fill_color=c, fill_opacity=0.12,
                                                 stroke_color=c, stroke_width=2), T(s_, 18, INK))
                         for s_, c in zip(steps, [VIOLET_C, ORANGE_C, BLUE_C, GREEN_C])])
        for b in boxes: b[1].move_to(b[0])
        boxes.arrange(RIGHT, buff=0.5).move_to(UP * 2.35)
        arrows = VGroup(*[Arrow(boxes[i].get_right(), boxes[i + 1].get_left(), buff=0.05, color=MUTE, stroke_width=3,
                                max_tip_length_to_length_ratio=0.35) for i in range(3)])
        self.play(LaggedStart(*[AnimationGroup(FadeIn(boxes[i], shift=RIGHT * 0.15), *( [GrowArrow(arrows[i - 1])] if i else []))
                                for i in range(4)], lag_ratio=0.6), run_time=2.2)
        self.next_slide()
        fig = self.img("rec", 4.3).move_to(LEFT * 2.75 + DOWN * 1.25)
        self.play(FadeIn(fig), FadeIn(self.wip()), FadeIn(self.cite("pseudo-data: 30-point spectrum with known covariance  ·  this work, in progress")), run_time=1.0)
        self.next_slide()
        res = VGroup(T("Recovered", 26, GREEN_C, BOLD),
                     bullets(["for all three forms of the correlated part,", "without telling the method which one",
                              "±0.02–0.15 from one 30-point data set"], 21, 0.15)).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        res.move_to(RIGHT * 3.6 + DOWN * 1.0)
        self.play(FadeIn(res, lag_ratio=0.2), run_time=0.8)


# =====================================================================
LAB = {"dET_deta": r"dE_T/d\eta", "mean_pT_pion": r"\langle p_T\rangle_\pi", "pT_fluct": r"\delta p_T/\langle p_T\rangle", "v22": r"v_2\{2\}"}
GLAB = {"yields": "yields", "mean_pT": "⟨pT⟩", "fluct": "pT fluct.", "flows": "flows"}


class S09Results(Talk):
    def construct(self):
        # ---------------- slide 11: ALICE data ----------------
        self.new("Preliminary: ALICE Pb–Pb data", 11, first=True,
                 notes="Now the real data: ALICE Pb-Pb at 2.76 TeV, the 110 points of the JETSCAPE analysis. Four of the "
                       "twelve observables around a smooth curve: the points sit deep inside the grey bands. Over all "
                       "observables the scatter is 1 to 12% of the error bars. Inferred uncorrelated fraction: 0.13 for "
                       "yields, 0.03-0.10 for the others: at least 97% of the variance is correlated. Independent errors "
                       "would give r = 1.")
        ALICE = ("Data: ALICE, PRL 106, 032301 (2011); PRC 94, 034903 (2016); PRC 88, 044910 (2013);\n"
                 "EPJC 74, 3077 (2014); PRL 107, 032301 (2011)  ·  analysis: this work, in progress")
        figL = self.img("s11_resid", 4.6).move_to(LEFT * 3.3 + DOWN * 0.25)
        ttlL = T("published points around a smooth fit", 20, INK, MEDIUM).next_to(figL, UP, buff=0.12)
        self.play(FadeIn(figL), FadeIn(ttlL), FadeIn(self.wip()), FadeIn(self.cite(ALICE)), run_time=1.2)
        self.next_slide()
        figR = self.img("s11_r", 4.15).move_to(RIGHT * 3.75 + DOWN * 0.05)
        ttl = T("inferred uncorrelated fraction", 20, INK, MEDIUM).next_to(figR, UP, buff=0.12).align_to(ttlL, UP)
        self.play(FadeIn(figR, shift=LEFT * 0.2), FadeIn(ttl), run_time=1.0)
        self.next_slide()
        msg = callout("Points scatter by 1–12% of their error bars  ⇒  ≥ 97% of the variance is correlated", 21, RED_C)
        msg.move_to(DOWN * 2.95)
        self.play(FadeIn(msg), run_time=0.6)

        # ---------------- slide 12: effect on the Bayesian analysis ----------------
        self.new("Preliminary: effect on the QGP Bayesian analysis", 12,
                 notes="JETSCAPE model, 17 parameters, same data; only the experimental covariance changes, full MCMC each "
                       "time. With the measured r: the shear viscosity band changes by at most 7%. The switching "
                       "temperature moves up by 1.4 sigma and is 60% wider; between 1.0 and 1.4 sigma for every choice "
                       "the data cannot fix. Assumed models with no uncorrelated part give up to 4 sigma, but with a bad "
                       "fit.")
        H = RES["Tsw"]
        e0 = self.img("s12_eta0", 3.6).move_to(LEFT * 3.45 + UP * 0.4)
        t0 = self.img("s12_tsw0", 3.6).move_to(RIGHT * 3.45 + UP * 0.4)
        e1 = self.img("s12_eta1", 3.6).move_to(e0)
        t1 = self.img("s12_tsw1", 3.6).move_to(t0)
        et = T("shear viscosity", 20, INK, MEDIUM).next_to(e0, UP, buff=0.12)
        tt = VGroup(T("most sensitive parameter:", 20, INK, MEDIUM), M(r"T_{\rm sw}", 28)).arrange(RIGHT, buff=0.12).next_to(t0, UP, buff=0.12)
        tt.align_to(et, DOWN)
        ref12 = self.cite("Model, emulator: JETSCAPE, PRC 103, 054904 (2021); JETSCAPE Summer School 2021.\n"
                          "Data: ALICE Pb–Pb 2.76 TeV (refs. on previous slide)  ·  this work, in progress")
        self.play(FadeIn(e0), FadeIn(t0), FadeIn(et), FadeIn(tt), FadeIn(self.wip()), FadeIn(ref12), run_time=1.0)
        self.next_slide()
        self.play(FadeIn(e1), FadeIn(t1), run_time=1.2)
        self.remove(e0, t0)
        sh = H["D_rbf05"]["shift"]
        shl = T(f"+{sh:.1f}σ, 60% wider", 18, RED_C, BOLD).move_to(t1.get_center() + RIGHT * 1.05 + DOWN * 0.05)
        self.play(FadeIn(shl), run_time=0.4)
        self.next_slide()
        msg = bullets(["η/s robust: band changes by at most 7%",
                       "Tsw: +1.0 to +1.4σ for every choice the data cannot fix",
                       "assumed models with no uncorrelated part: up to 4σ, but a bad fit"], 19, 0.1, width=12.0)
        msg.move_to(DOWN * 2.45)
        self.play(FadeIn(msg, lag_ratio=0.3), run_time=0.8)

        # ---------------- slide 13: scaled spectra ----------------
        self.new("The sign is not fixed: scaled spectra", 13,
                 notes="A second case, from our scaled-spectra study. Scaled pion spectra prefer a small nucleon width, "
                       "integrated observables a large one. Propagating the raw-spectrum uncertainties gives correlated "
                       "errors 50-70% of the original size, and the tension becomes equal or stronger in all eight "
                       "alternatives. Correlations can weaken or strengthen a conclusion.")
        img = ImageMobject(os.path.join(HERE, "fig_w_short.png")).scale_to_fit_width(7.2).move_to(LEFT * 3.25 + DOWN * 0.1)
        txt = VGroup(T("Scaled pion spectra prefer a small", 22), T("nucleon width (≈ 0.5 fm); integrated", 22),
                     T("observables prefer ≈ 1 fm.", 22)).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        b = bullets(["correlated errors from the raw spectra:", "50–70% of the original size",
                     "tension equal or stronger in all 8 variants"], 21, 0.15)
        right = VGroup(txt, b).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to(RIGHT * 3.6 + UP * 0.6)
        msg = callout("Correlations can weaken\nor strengthen a conclusion", 22, RED_C, width=5.6).next_to(right, DOWN, buff=0.45, aligned_edge=LEFT)
        cite = self.cite("Scaled spectra: Domingues et al., arXiv:2602.22490  ·  data: ALICE, PRC 88, 044910 (2013)\n"
                         "correlated-error propagation: this work, in progress")
        self.play(FadeIn(img), FadeIn(txt), FadeIn(cite), FadeIn(self.wip()), run_time=0.8)
        self.play(FadeIn(b, lag_ratio=0.3), run_time=0.7)
        self.play(FadeIn(msg), run_time=0.5)


# =====================================================================
class S10Summary(Talk):
    def construct(self):
        self.new("Take-home messages", 14, first=True,
                 notes="QGP properties come from comparing models with data, and the answer depends on how the "
                       "uncertainties are described. Correlations can turn an exclusion into a good fit and vice versa. "
                       "The published points themselves tell us how much of the uncertainty is correlated; for ALICE, at "
                       "least 97%. With it: eta/s robust, T_sw shifts by about one sigma. Next: correlations between "
                       "observables. Request to experiments: publish covariance matrices. Thank you.")
        items = [("1", "Uncertainties are correlated, but only error bars are published.", BLUE_C),
                 ("2", "It matters: correlations can turn an exclusion into a good fit, and back.", RED_C),
                 ("3", "Smoothness lets the published points reveal the uncorrelated part:\nproof of concept works; ALICE data ≥ 97% correlated.", GREEN_C),
                 ("4", "In the QGP analysis: η/s robust, Tsw shifts by ~1σ (preliminary).", ORANGE_C)]
        rows = VGroup()
        for n_, s_, c in items:
            circ = Circle(radius=0.28, fill_color=c, fill_opacity=1, stroke_width=0)
            num = T(n_, 22, WHITE, BOLD).move_to(circ)
            t = T(s_, 24)
            rows.add(VGroup(VGroup(circ, num), t).arrange(RIGHT, buff=0.35, aligned_edge=UP))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.42).move_to(UP * 0.45 + LEFT * 0.2)
        for r_ in rows:
            self.play(FadeIn(r_, shift=RIGHT * 0.2), run_time=0.5)
            self.next_slide()
        req = callout("To experiments: please publish covariance matrices, or uncertainties split by source.", 21, BLUE_C)
        req.move_to(DOWN * 2.35)
        self.play(FadeIn(req), run_time=0.5)
        self.next_slide()
        ty = T("Thank you!", 40, RED_H, BOLD).move_to(DOWN * 3.25)
        self.play(Write(ty), run_time=0.8)


# =====================================================================
# Backup slides: static pages of backup/backup.pdf (numbered B1..Bn on the page), no animation.
from backup_notes import NOTES as BNOTES


class S11Backup(Slide):
    skip_reversing = True

    def construct(self):
        import glob
        pages = sorted(glob.glob(os.path.join(HERE, "backup", "png", "b-*.png")))
        assert len(pages) == len(BNOTES), (len(pages), len(BNOTES))
        cur = None
        for k, (p, (title, when, say)) in enumerate(zip(pages, BNOTES), start=1):
            im = ImageMobject(p).scale_to_fit_width(FW)
            self.next_slide(notes=f"B{k} · {title}. When: {when} Say: {say}")
            if cur is not None:
                self.remove(cur)
            self.add(im)
            cur = im
            self.wait(0.1)

"""Fig. 1: schematic of the two models and of the two kinds of universality (no data).

    python plot.py        # writes fig1.pdf
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.special import erf

FS = 10
plt.rcParams.update({
    "text.usetex": False,
    "mathtext.fontset": "dejavusans",
    "font.size": FS,
    "axes.linewidth": 0.7,
})

C_IN = "#3B6FB6"
C_FEAT = "#5A9E6F"
C_TRAIN = "#D9822B"
C_FIX = "#A8A8A8"
C_OUT = "#3A3A3A"
C_TXT = "#555555"
C_F = "#C0392B"

OUTPUT = Path(__file__).resolve().parent / "fig1.pdf"
W, H = 6.0, 5.4
fig = plt.figure(figsize=(W, H))


def net_ax(rect):
    ax = fig.add_axes(rect)
    X = rect[2] * W / (rect[3] * H)
    ax.set_xlim(0, X); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.axis("off")
    return ax, X


def node(ax, x, y, r, fc, text=None, fs=8):
    ax.add_patch(Circle((x, y), r, fc=fc, ec="k", lw=0.5, zorder=3))
    if text:
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=4, color="white")


def edge(ax, p, q, color, lw, alpha=1.0):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, alpha=alpha, zorder=1,
            solid_capstyle="round")


def bracket(ax, x, y0, y1, label, side="left"):
    dx = 0.04 if side == "left" else -0.04
    ax.plot([x + dx, x, x, x + dx], [y0, y0, y1, y1], color=C_TXT, lw=0.8, zorder=4)
    if side == "left":
        ax.text(x - 0.05, (y0 + y1) / 2, label, ha="right", va="center", color=C_TXT, zorder=5,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    else:
        ax.text(x + 0.05, (y0 + y1) / 2, label, ha="left", va="center", color=C_TXT)


def ptitle(x, y, s):
    fig.text(x, y, s, ha="left", va="top", fontsize=FS + 2)


r = 0.05
ys_ft = np.linspace(0.20, 0.80, 6)
ys_in = np.linspace(0.30, 0.70, 4)

# ---------------- (a) RFM ----------------
axa, Xa = net_ax([0.01, 0.63, 0.50, 0.31])
ptitle(0.01, 0.99, "(a) RFM")
xin = [(0.38, y) for y in ys_in]
xft = [(1.00, y) for y in ys_ft]
xo = (1.55, 0.50)
for p in xin:
    for q in xft:
        edge(axa, p, q, C_FIX, 0.45, 0.8)
for q in xft:
    edge(axa, q, xo, C_TRAIN, 1.3)
for p in xin:
    node(axa, *p, r, C_IN)
for q in xft:
    node(axa, *q, r, C_FEAT, text=r"$\sigma$")
node(axa, *xo, r * 1.3, C_OUT, text=r"$\Sigma$", fs=9)
axa.text(xo[0] + 0.10, xo[1], r"$f$", ha="left", va="center")
bracket(axa, 0.28, ys_in[0] - r, ys_in[-1] + r, r"$d$")
bracket(axa, 0.90, ys_ft[0] - r, ys_ft[-1] + r, r"$N$")
axa.text(0.69, 0.98, r"$\boldsymbol{\Theta}$ fixed", ha="center", va="top", color=C_TXT)
axa.text(1.33, 0.98, r"$\mathbf{a}$ trained", ha="center", va="top", color=C_TRAIN)
axa.text(0.38, 0.06, r"$\mathbf{x}\sim\mathcal{N}(0,I_d)$", ha="center", va="center")
axa.text(1.05, 0.06, r"nonlinear $\sigma$", ha="center", va="center", color=C_FEAT)

# ---------------- (b) ILRM ----------------
axb, Xb = net_ax([0.55, 0.63, 0.44, 0.31])
ptitle(0.55, 0.99, "(b) ILRM")
xft_b = [(0.42, y) for y in ys_ft]
xo_b = (0.97, 0.50)
for q in xft_b:
    edge(axb, q, xo_b, C_TRAIN, 1.3)
for q in xft_b:
    node(axb, *q, r, C_IN)
node(axb, *xo_b, r * 1.3, C_OUT, text=r"$\Sigma$", fs=9)
axb.text(xo_b[0] + 0.10, xo_b[1], r"$f$", ha="left", va="center")
bracket(axb, 0.32, ys_ft[0] - r, ys_ft[-1] + r, r"$N$")
axb.text(0.75, 0.98, r"$\mathbf{a}$ trained", ha="center", va="top", color=C_TRAIN)
axb.text(0.42, 0.06, r"$\mathbf{x}\sim\mathcal{N}(0,I_N)$", ha="center", va="center")


# ---------------- helpers ----------------
def Fscal(u):
    u = np.asarray(u, float)
    return (4*np.sqrt(u)*np.exp(-u) - 2*np.sqrt(2*u)*np.exp(-2*u))/np.sqrt(np.pi) \
        + 2*(1+2*u)*erf(np.sqrt(u)) - (1+4*u)*erf(np.sqrt(2*u))


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    ax.minorticks_off()


def alpha_strip(rect, lo, hi, color, label):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 2.0); ax.set_ylim(0, 1)
    for sp in ["left", "right", "top"]:
        ax.spines[sp].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks([0, 1]); ax.set_xticklabels([r"$0$", r"$1$"])
    ax.tick_params(axis="x", length=3, pad=1)
    ax.axvspan(lo, hi, ymin=0, ymax=1.0, color=color, alpha=0.35, lw=0)
    ax.text(2.06, 0.0, r"$\alpha$", ha="left", va="center")
    ax.text((lo + hi) / 2 if hi - lo < 1 else 1.0, 1.15, label, ha="center", va="bottom",
            color=color, fontsize=FS)
    return ax


# ---------------- (c) corresponding states ----------------
ptitle(0.01, 0.585, "(c) Corresponding states")
alpha_strip([0.10, 0.465, 0.36, 0.035], 0.0, 2.0, C_FEAT, r"any $\alpha$, all $t^*$")
axc = fig.add_axes([0.10, 0.07, 0.36, 0.33])


def g_red(x):
    return 0.25 + 0.75*np.exp(-5*x) + 0.55*(1 - np.exp(-x/1.5))


cs_models = [(1.0, 1.0, "#2F5A9C", "o"), (0.5, 1.6, C_TRAIN, "s"),
             (2.2, 0.7, "#8C564B", "^"), (1.4, 2.3, "#8E5EA2", "D")]
xs = np.linspace(0, 4, 300)
axc.plot(xs, g_red(xs), color=C_FEAT, lw=2.6, zorder=0)
for k, (t0, e0, c, mk) in enumerate(cs_models):
    ts = np.linspace(0.0, 3.8, 8) + 0.12*k
    axc.plot(ts, g_red(ts), mk, ms=4, mfc="white", mec=c, mew=0.9)
axc.set_xlim(0, 4); axc.set_ylim(0, 2.0)
axc.axvspan(0, 4, color=C_FEAT, alpha=0.10, lw=0, zorder=-1)
clean(axc)
axc.set_xlabel(r"$t^*$", labelpad=2); axc.set_ylabel(r"$\varepsilon_g^*$", labelpad=2)
ins = axc.inset_axes([0.42, 0.52, 0.55, 0.44])
t = np.linspace(0, 8, 400)
for t0, e0, c, mk in cs_models:
    ins.plot(t, e0*g_red(t/t0), color=c, lw=1.0)
ins.set_xlim(0, 8); ins.set_ylim(0, 2.6)
clean(ins)
ins.set_xlabel(r"$t$", labelpad=1, fontsize=FS - 1)
ins.set_ylabel(r"$\varepsilon_g-\sigma_y^2$", labelpad=1, fontsize=FS - 1)

# ---------------- (d) critical universality ----------------
ptitle(0.51, 0.585, "(d) Critical universality")
alpha_strip([0.61, 0.465, 0.36, 0.035], 0.92, 1.08, C_F, r"$|1-\alpha|\ll1$, $t^*\gg1$")
axd = fig.add_axes([0.61, 0.07, 0.36, 0.33])
axd.set_xscale("log"); axd.set_yscale("log")
models = {"RFM": (1.7, 1.6, 2.0, "#2F5A9C", "-"), "ILRM": (1.0, 1.0, 1.0, C_OUT, "--")}
eps_list = [0.2, 0.1, 0.05]
alphas = [0.45, 0.7, 1.0]
tt = np.logspace(-1.5, 5, 500)
curves = []
for name, (g, D, corr, c, ls) in models.items():
    for eps, a in zip(eps_list, alphas):
        E = D/eps*Fscal(eps**2*tt/(4*g)) + corr*np.exp(-tt/0.4)
        curves.append((tt, E, c, ls, a))
        axd.plot(eps**2*tt/(4*g), eps*E/D, color=c, ls=ls, lw=0.9, alpha=a)
uu = np.logspace(-5, 3, 400)
axd.plot(uu, Fscal(uu), color=C_F, lw=2.6, zorder=0)
axd.set_xlim(1e-4, 1e3); axd.set_ylim(1e-3, 3)
axd.axvspan(1e-2, 1e3, color=C_F, alpha=0.08, lw=0, zorder=-1)
clean(axd)
axd.set_xlabel(r"$u=ϵ^2t^*/4g_M$", labelpad=2)
axd.set_ylabel(r"$|ϵ|\,\mathcal{E}_M^*/D_M^*$", labelpad=2)
axd.text(0.04, 0.93, r"$\mathcal{F}(u)$", transform=axd.transAxes, ha="left", va="top", color=C_F)
ins2 = axd.inset_axes([0.47, 0.07, 0.50, 0.42])
ins2.set_xscale("log"); ins2.set_yscale("log")
for x, y, c, ls, a in curves:
    ins2.plot(x, y, color=c, ls=ls, lw=0.9, alpha=a)
ins2.set_xlim(3e-2, 1e5); ins2.set_ylim(5e-2, 60)
clean(ins2)
ins2.set_xlabel(r"$t^*$", labelpad=1, fontsize=FS - 1)
ins2.set_ylabel(r"$\mathcal{E}_M^*$", labelpad=1, fontsize=FS - 1)
ins2.plot([], [], color="#2F5A9C", lw=1.0, label="RFM")
ins2.plot([], [], color=C_OUT, ls="--", lw=1.0, label="ILRM")
ins2.legend(frameon=False, fontsize=FS - 2, loc="lower right", handlelength=1.5,
            borderaxespad=0.1, labelspacing=0.2)

fig.savefig(OUTPUT)
print("wrote", OUTPUT)

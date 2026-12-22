"""Fig. 4: critical behavior near the interpolation threshold.

    python plot.py        # reads data/, prints the fitted values, writes fig4.pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.text import Text

import analysis as an

OUTPUT = Path(__file__).resolve().parent / "fig4.pdf"

T_MAX_CD = 4.0e4                                             # (c), (d) show t <= T_MAX_CD
DISTANCES = [0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045]   # |alpha - 1| in (c), (d)
COLORS = ["C0", "C1", "C2", "C9", "C4", "C5", "C7"]
MARKERS = ["o", "s", "^", "D", "v", "<", ">"]
FONT, TEXT_SCALE, TITLE_FONT = 15, 17 / 15, 24


def panel_a(ax, r):
    for fit_alphas, far_alphas, marker, color, (m, b), end in [
            (an.FIT_BELOW, an.FAR_BELOW, "o", "C0", r.fit_below, r.alpha_c_ends[0]),
            (an.FIT_ABOVE, an.FAR_ABOVE, "s", "C1", r.fit_above, r.alpha_c_ends[1])]:
        for alphas, face in [(fit_alphas, "none"), (far_alphas, color)]:
            ax.errorbar(alphas, [r.eg_inf[a] ** (-1.0 / r.p_best) for a in alphas], yerr=[r.z_err[a] for a in alphas],
                        fmt=marker, linestyle="none", markersize=5, color=color, markerfacecolor=face,
                        markeredgewidth=1.3, capsize=3, elinewidth=1.3, capthick=1.3, zorder=4)
        edge = min(fit_alphas) if end > min(fit_alphas) else max(fit_alphas)
        x = np.linspace(edge, end, 300)
        ax.plot(x, m * x + b, "-", color=color, linewidth=2.2)
        x = np.linspace(min(far_alphas + [edge]), max(far_alphas + [edge]), 100)
        ax.plot(x, m * x + b, "--", color=color, linewidth=1.5, zorder=3)

    alpha_c = np.mean(r.alpha_c_ends)
    low, median, high = an.interval(r.alpha_c_boot)
    ax.errorbar(alpha_c, 0, xerr=[[max(0, alpha_c - low)], [max(0, high - alpha_c)]], fmt="D", color="black",
                markersize=6, capsize=4, elinewidth=2, zorder=5)
    ax.axvline(1.0, ymax=0.50, color="gray", linestyle=":", linewidth=1.5)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$[\epsilon_g(\infty)]^{-1/p_{\rm best}}$")

    lines = [r"$\alpha_c^{{\rm fit}}={:.4f}^{{+{:.4f}}}_{{-{:.4f}}}$".format(median, *an.errors(r.alpha_c_boot))]
    lines += [r"$\mathrm{{slope}}_{}={:+.3f}^{{+{:.3f}}}_{{-{:.3f}}}$".format(s, r.slope[s], *an.errors(r.slope_boot[s]))
              for s in "-+"]
    box = ax.text(0.022, 0.08, "\n".join(lines), transform=ax.transAxes, fontsize=12, ha="left", va="bottom",
                  bbox=dict(boxstyle="square,pad=0.4", facecolor="white", edgecolor="black", linewidth=1.0))

    inset = ax.inset_axes([0.42, 0.60, 0.33, 0.33])
    best = np.isclose(r.p_inset, r.p_best)
    style = dict(fmt="o", linestyle="none", markersize=4, markerfacecolor="none", capsize=2)
    inset.errorbar(r.p_inset[~best], r.gap[~best], yerr=r.gap_err[~best], **style)
    low, _, high = an.interval(r.p_boot)
    inset.errorbar(r.p_best, r.gap[best], yerr=r.gap_err[best], color="red", zorder=5,
                   xerr=[[max(0, r.p_best - low)], [max(0, high - r.p_best)]], **style)
    inset.axvline(r.p_best, color="red", linestyle=":", linewidth=1.5)
    inset.text(0.5, 0.95, r"$p_{{\rm best}}={:.2f}^{{+{:.2f}}}_{{-{:.2f}}}$".format(r.p_best, *an.errors(r.p_boot)),
               transform=inset.transAxes, fontsize=13, ha="center", va="top", color="black",
               bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=6)
    inset.set_xlabel(r"$p$", fontsize=13, labelpad=1)
    inset.set_ylabel(r"$|\alpha_c^+-\alpha_c^-|$", fontsize=13)
    inset.tick_params(labelsize=12)
    inset.set_xlim(0.89, 1.11)
    return box


def panel_b(ax, r):
    t, mean = r.t_critical, r.eg_critical.mean(axis=0)
    sem = r.eg_critical.std(axis=0, ddof=1) / np.sqrt(len(r.eg_critical))
    bars = np.unique(np.clip(np.searchsorted(t, np.logspace(np.log10(t[0]), np.log10(t[-1]), 13)), 0, len(t) - 1))
    omegas = [0.40, 0.45, 0.50, 0.55, 0.60]
    colors = plt.cm.viridis(np.linspace(0.0, 0.9, len(omegas)))
    for omega, color in zip(omegas, colors):
        ax.plot(t, mean / t**omega, "-", color=color, linewidth=2.0, label=rf"$\omega={omega:.2f}$")
        ax.errorbar(t[bars], (mean / t**omega)[bars], yerr=(sem / t**omega)[bars], fmt="none", ecolor=color, capsize=2)
    ax.axhline(r.B, color="black", linestyle="--", linewidth=1.5, zorder=0)
    ax.text(0.45, r.B + 0.03, r"$B={:.3f}^{{+{:.3f}}}_{{-{:.3f}}}$".format(r.B, *an.errors(r.B_boot)),
            transform=ax.get_yaxis_transform(), ha="left", va="bottom", color=colors[2])
    ax.set_xscale("log")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\epsilon_g(t)\,/\,t^{\omega}$")
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylim(top=2.6)

    inset = ax.inset_axes([0.46, 0.64, 0.51, 0.32])
    band = np.quantile(r.residual_boot, [0.16, 0.84], axis=0)
    inset.fill_between(an.OMEGA_GRID, 100 * band[0], 100 * band[1], color="C0", alpha=0.25, linewidth=0)
    inset.plot(an.OMEGA_GRID, 100 * r.residual, "-", color="C0", linewidth=2.2)
    low, _, high = an.interval(r.omega_boot)
    minus, plus = max(0, r.omega_best - low), max(0, high - r.omega_best)
    inset.errorbar(r.omega_best, 100 * r.residual.min(), xerr=[[minus], [plus]], fmt="o", color="red", markersize=7,
                   capsize=4, elinewidth=2, zorder=5)
    inset.axvline(0.5, color="gray", linestyle=":", linewidth=1.5)
    inset.text(0.5, 0.97, rf"$\omega_{{\rm best}}={r.omega_best:.2f}^{{+{plus:.2f}}}_{{-{minus:.2f}}}$",
               transform=inset.transAxes, ha="center", va="top", fontsize=12, color="black",
               bbox=dict(facecolor="white", edgecolor="none", pad=1.0), zorder=6)
    inset.set_xlabel(r"$\omega$", fontsize=12, labelpad=1)
    inset.set_ylabel("rms rel. res. (%)", fontsize=11, labelpad=3)
    inset.tick_params(labelsize=10)


def panel_cd(ax, r, side):
    D, g, sign = r.D[side], r.g[side], -1 if side == "-" else 1
    inset = ax.inset_axes([0.36, 0.16, 0.55, 0.50])
    for distance, color, marker in sorted(zip(DISTANCES, COLORS, MARKERS), reverse=side == "-"):
        t, mean, sem = an.load_statistics(1 + sign * distance)
        keep = t <= T_MAX_CD
        t, mean, sem = t[keep], mean[keep], sem[keep]
        u = r.kappa * distance**2 * an.GAMMA * t / (4.0 * g)
        style = dict(fmt=marker, linestyle="none", color=color, markerfacecolor="none")
        i = np.arange(0, len(t), len(t) // 25)
        ax.errorbar(u[i], distance * mean[i] / D, yerr=distance * sem[i] / D, markersize=4.5, capsize=2,
                    label=f"${distance:.3f}$", **style)
        i = np.arange(0, len(t), len(t) // 12)
        inset.errorbar(t[i] / 1e4, mean[i], yerr=sem[i], markersize=4.0, capsize=1.5, elinewidth=1.0, **style)

    # scaling function, with the 68% band from the errors of D and g
    u = np.linspace(0.0, ax.get_xlim()[1], 2500)
    curves = (r.D_boot[side] / D)[:, None] * an.scaling_function((g / r.g_boot[side])[:, None] * u)
    band = np.quantile(curves, [0.16, 0.84], axis=0)
    ax.fill_between(u, band[0], band[1], color="red", alpha=0.3, linewidth=0, zorder=29)
    ax.plot(u, an.scaling_function(u), color="red", linewidth=1.8, label=r"$\mathcal{F}(u)$", zorder=30)

    difference = r"1-\alpha" if side == "-" else r"\alpha-1"
    ax.set_xlabel(rf"$u=\dfrac{{\kappa({difference})^2\gamma t}}{{4g_{side}}}$")
    ax.set_ylabel(rf"$\dfrac{{({difference})\epsilon_g(t)}}{{D_{side}}}$")
    inset.set_xlim(0.0, T_MAX_CD / 1e4)
    inset.set_ylim(bottom=0.0)
    inset.set_xlabel(r"$t\ (\times 10^4)$", fontsize=13, labelpad=1)
    inset.set_ylabel(r"$\epsilon_g(t)$", fontsize=13, labelpad=2)
    inset.tick_params(labelsize=11)


def scale_text(fig, factor, keep):
    """Multiply all font sizes by `factor`, except for the text object `keep`."""
    fig.canvas.draw()
    ticks = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            labels = axis.get_ticklabels()
            ticks.update(id(label) for label in labels)
            if labels:
                axis.set_tick_params(labelsize=labels[0].get_fontsize() * factor)
    for text in fig.findobj(Text):
        if id(text) not in ticks and text is not keep:
            text.set_fontsize(text.get_fontsize() * factor)


def main():
    r = an.analyze()
    an.report(r)

    plt.rcParams.update({k: FONT for k in ("font.size", "axes.labelsize", "axes.titlesize", "xtick.labelsize",
                                           "ytick.labelsize", "legend.fontsize")})
    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(2, 2, figsize=(14, 11))
    box = panel_a(ax_a, r)
    panel_b(ax_b, r)
    panel_cd(ax_c, r, "-")
    panel_cd(ax_d, r, "+")
    titles = [(ax_a, "(a)"), (ax_b, r"(b) $\alpha=1$"), (ax_c, r"(c) $\alpha<1$"), (ax_d, r"(d) $\alpha>1$")]
    for ax, title in titles:
        ax.set_title(title, loc="left")
    fig.tight_layout()

    handles, labels = ax_d.get_legend_handles_labels()
    order = [k for k in range(len(labels)) if "F" not in labels[k]] + [k for k in range(len(labels)) if "F" in labels[k]]
    legend = fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="center right",
                        bbox_to_anchor=(1.0, 0.5), frameon=False, title=r"$|ϵ|=|1-\alpha|$", title_fontsize=FONT,
                        handletextpad=0.4, alignment="left")
    scale_text(fig, TEXT_SCALE, keep=box)
    for ax, title in titles:
        ax.set_title(title, loc="left", fontsize=TITLE_FONT)

    # widen the figure by the width of the legend, so that the panels keep their size
    fig.canvas.draw()
    width, height = fig.get_size_inches()
    total = width + legend.get_window_extent().width / fig.dpi + 0.15
    fig.set_size_inches(total, height)
    fig.tight_layout(rect=(0.0, 0.0, width / total, 1.0))
    position = ax_c.get_position()
    legend.set_bbox_to_anchor((1.0, 0.5 * (position.y0 + position.y1)))

    fig.savefig(OUTPUT)
    print("wrote", OUTPUT)


if __name__ == "__main__":
    main()

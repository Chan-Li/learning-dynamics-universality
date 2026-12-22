import os
import glob
import math

import torch
import matplotlib
import matplotlib.lines
import matplotlib.text
import matplotlib.transforms
import matplotlib.pyplot as plt


# ============================================================
# 2 x 2 figure
#
#   (a) figureA.py : [eps_g^inf]^{-1/p} vs alpha, alpha_c and p
#   (b) alpha = 1  : eps_g(t) / t^omega vs t, with the RMS relative
#                    residual of a + B_{alpha=1} t^omega vs omega as inset
#   (c) alpha < 1  : scaling collapse, DATA/DATA_STABLE runs, with
#                    the raw eps_g(t) of the same runs as inset
#   (d) alpha > 1  : same for alpha > 1
#
# A_-, A_+, B_{alpha=1}, s_-, s_+ are given in the caption (printed
# when this script runs), not drawn in (c), (d).
#
# Output: figure_2x2.pdf / figure_2x2.png
#
# (a) is drawn by running figureA.py itself with plt.subplots
# redirected to the (a) axes, so figureA.py stays the single
# source of that panel. (c), (d) use the collapse variables,
# A_MINUS, A_PLUS (per-branch slopes of (a), p = 1, alpha_c = 1)
# and S_MINUS, S_PLUS of figureC.py.
# ============================================================

OUTPUT = "figure_2x2"

FONT_SIZE = 15

# all text is scaled by this factor at the end (see FINAL)
FONT_SCALE = 17 / 15

# set before the axes are created: figureC.py sets the same
# sizes, but only after these axes already exist
plt.rcParams.update({
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
})

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 11),
)

ax_a, ax_b, ax_c, ax_d = axes.flatten()


# ============================================================
# (a) figureA.py, drawn into ax_a
# ============================================================

_subplots = plt.subplots
_tight_layout = plt.tight_layout
_show = plt.show

plt.subplots = lambda *args, **kwargs: (fig, ax_a)
plt.tight_layout = lambda *args, **kwargs: None
plt.show = lambda *args, **kwargs: None

ns_a = {}
exec(open("figureA.py").read(), ns_a)

plt.subplots = _subplots
plt.tight_layout = _tight_layout

ax_a.set_title(
    "(a)",
    loc="left",
)


# ============================================================
# figureC.py: collapse variables, F(x), A_-, A_+, s_-, s_+, B_{alpha=1}
# ============================================================

ns_c = {}
exec(open("figureC.py").read(), ns_c)

plt.show = _show

# A of (c), (d) (figureC.A_RFM) and the slope label of (a)
# (figureA.A_FROM_SLOPE) are computed separately from the same
# converged runs; they must agree, or the alpha selections differ
assert abs(ns_c["A_RFM"] - ns_a["A_FROM_SLOPE"]) < 1e-9, (
    ns_c["A_RFM"],
    ns_a["A_FROM_SLOPE"],
)

# same for the per-branch amplitudes: (c) uses A_- and (d) A_+,
# 1 / |slope_pm| of the p = 1, alpha_c = 1 slopes printed in (a)
for _key in ("A_MINUS", "A_PLUS"):
    assert abs(ns_c[_key] - ns_a[_key]) < 1e-9, (
        _key,
        ns_c[_key],
        ns_a[_key],
    )


scaling_function = ns_c["scaling_function"]
collapse_variables = ns_c["collapse_variables"]
MARKERS = ns_c["MARKERS"]


# ============================================================
# (b) alpha = 1: eps_g(t) / t^omega
#
# q = 2 (p = 1) predicts eps_g ~ t^{1/2}; the curve that stays
# flat at late times gives the actual exponent.
# ============================================================

# 20 runs to T = 1e6 (2026-10-12; also sets B_{alpha=1} in
# figureC.py). The earlier data_rfm_alpha1/ has 10 runs to T = 6e5.
ALPHA1_DIR = "DATA/CRITICAL/data_rfm_alpha1_T1e6/"

OMEGA_VALUES = [0.40, 0.45, 0.50, 0.55, 0.60]

T_MIN_B = 100.0

# error bars at points evenly spaced in log t
N_ERRORBARS_B = 13

runs = [
    torch.load(
        f,
        map_location="cpu",
        weights_only=True,
    )
    for f in sorted(
        glob.glob(
            os.path.join(
                ALPHA1_DIR,
                "run_*.pt",
            )
        )
    )
]

t_b = torch.as_tensor(runs[0]["time"]).double()

eg_runs = torch.stack(
    [
        torch.as_tensor(run["eg"]).double()
        for run in runs
    ]
)

keep = t_b >= T_MIN_B

t_b = t_b[keep]
eg_runs = eg_runs[:, keep]

n_runs = eg_runs.shape[0]

eg_b = eg_runs.mean(dim=0)
eg_b_sem = eg_runs.std(dim=0) / n_runs**0.5

# inset of the ratio version of (b): [x0, y0, width, height] in
# axes fractions, and the extended top of the y axis that makes room
INSET_B_BOUNDS = [0.46, 0.64, 0.51, 0.32]
INSET_B_YMAX = 2.6


def plot_b_ratio():

    idx_err = torch.unique(
        torch.searchsorted(
            t_b.contiguous(),
            torch.logspace(
                torch.log10(t_b[0]).item(),
                torch.log10(t_b[-1]).item(),
                N_ERRORBARS_B,
                dtype=torch.float64,
            ),
        ).clamp(max=len(t_b) - 1)
    )

    colors_b = plt.cm.viridis(
        torch.linspace(0.0, 0.9, len(OMEGA_VALUES)).tolist()
    )

    for omega, color in zip(OMEGA_VALUES, colors_b):

        y = eg_b / t_b**omega
        yerr = eg_b_sem / t_b**omega

        ax_b.plot(
            t_b,
            y,
            "-",
            color=color,
            linewidth=2.0,
            label=rf"$\omega={omega:.2f}$",
        )

        ax_b.errorbar(
            t_b[idx_err],
            y[idx_err],
            yerr=yerr[idx_err],
            fmt="none",
            ecolor=color,
            capsize=2,
        )

    # late-time level of the flat omega = 1/2 curve: B_{alpha=1}, the
    # fit eps_g = B sqrt(t) over figureC.B_FIT_T (the B that fixes s)
    b_alpha1 = ns_c["B_ALPHA1"]

    ax_b.axhline(
        b_alpha1,
        color="black",
        linestyle="--",
        linewidth=1.5,
        zorder=0,
    )

    # above the line, in the gap between the omega = 0.50 and 0.45
    # curves; error = bootstrap 68% over the runs (figureC.S_BOOT); in the
    # colour of the omega = 0.50 curve, whose plateau B_{alpha=1} is
    ax_b.text(
        0.45,
        b_alpha1 + 0.03,
        rf"$B={b_alpha1:.3f}"
        rf"^{{+{ns_c['B_ALPHA1_ERR_PLUS']:.3f}}}"
        rf"_{{-{ns_c['B_ALPHA1_ERR_MINUS']:.3f}}}$",
        transform=ax_b.get_yaxis_transform(),
        ha="left",
        va="bottom",
        color=colors_b[OMEGA_VALUES.index(0.50)],
    )

    ax_b.set_xscale("log")

    ax_b.set_xlabel(r"$t$")

    ax_b.set_ylabel(r"$\epsilon_g(t)\,/\,t^{\omega}$")

    ax_b.set_title(
        r"(b) $\alpha=1$",
        loc="left",
    )

    # one column on the left, so the inset fits to its right
    ax_b.legend(
        frameon=False,
        loc="upper left",
        ncol=1,
    )

    # residual of a + B t^omega vs omega as an inset, top right, in the
    # room above the omega = 0.40 curve (y axis extended for it)
    ax_b.set_ylim(top=INSET_B_YMAX)

    plot_b_residual(ax_b.inset_axes(INSET_B_BOUNDS))


# ------------------------------------------------------------
# inset of (b): for every omega fit eps_g = a + B_{alpha=1} t^omega on
# t >= T_FIT_MIN_B (points evenly spaced in log t, relative
# residuals, as in figureB.py); the RMS relative residual is
# smallest at the actual exponent. Error band and omega_best
# interval from a bootstrap over the independent runs.
# ------------------------------------------------------------

OMEGA_SCAN = torch.linspace(
    0.40,
    0.60,
    201,
    dtype=torch.float64,
)

T_FIT_MIN_B = 1.0e3
N_FIT_B = 150

N_BOOT_B = 1000
BOOT_SEED_B = 12345


def rms_rel_residual(eg_curve, idx_fit):
    """
    RMS relative residual of eps_g = a + B_{alpha=1} t^omega for every omega
    in OMEGA_SCAN (weighted least squares, weights 1/eps_g).
    """

    t_fit = t_b[idx_fit]
    y = eg_curve[idx_fit]
    w = 1.0 / y

    rms = []

    for omega in OMEGA_SCAN.tolist():

        X = torch.stack(
            [
                torch.ones_like(t_fit),
                t_fit**omega,
            ],
            dim=1,
        )

        coef = torch.linalg.lstsq(
            X * w[:, None],
            (y * w)[:, None],
        ).solution.flatten()

        rel_res = (y - X @ coef) / y

        rms.append(
            torch.sqrt(torch.mean(rel_res**2)).item()
        )

    return torch.tensor(
        rms,
        dtype=torch.float64,
    )


def plot_b_residual(ax):

    # compact: drawn into an inset of (b) (no legend, no B label,
    # small fonts)


    idx_fit = torch.unique(
        torch.searchsorted(
            t_b.contiguous(),
            torch.logspace(
                torch.log10(torch.tensor(T_FIT_MIN_B)).item(),
                torch.log10(t_b[-1]).item(),
                N_FIT_B,
                dtype=torch.float64,
            ),
        ).clamp(max=len(t_b) - 1)
    )

    rms_central = rms_rel_residual(eg_b, idx_fit)

    i_best = int(torch.argmin(rms_central))
    omega_best = OMEGA_SCAN[i_best].item()

    # bootstrap over runs
    generator = torch.Generator().manual_seed(BOOT_SEED_B)

    rms_boot = []
    omega_boot = []

    for _ in range(N_BOOT_B):

        idx = torch.randint(
            n_runs,
            (n_runs,),
            generator=generator,
        )

        rms = rms_rel_residual(
            eg_runs[idx].mean(dim=0),
            idx_fit,
        )

        rms_boot.append(rms)
        omega_boot.append(OMEGA_SCAN[int(torch.argmin(rms))].item())

    rms_boot = torch.stack(rms_boot)

    omega_boot = torch.tensor(
        omega_boot,
        dtype=torch.float64,
    )

    band = torch.quantile(
        rms_boot,
        torch.tensor([0.16, 0.84], dtype=torch.float64),
        dim=0,
    )

    omega_q = torch.quantile(
        omega_boot,
        torch.tensor([0.16, 0.50, 0.84], dtype=torch.float64),
    )

    print(
        f"(b) omega_best = {omega_best:.3f} | bootstrap median "
        f"{omega_q[1]:.3f}, 68% = [{omega_q[0]:.3f}, {omega_q[2]:.3f}] "
        f"| min rms = {100 * rms_central[i_best]:.2f}%"
    )

    ax.fill_between(
        OMEGA_SCAN,
        100 * band[0],
        100 * band[1],
        color="C0",
        alpha=0.25,
        linewidth=0,
        label="bootstrap 68%",
    )

    ax.plot(
        OMEGA_SCAN,
        100 * rms_central,
        "-",
        color="C0",
        linewidth=2.2,
        label="data",
    )

    # omega_best with its bootstrap 68% interval
    ax.errorbar(
        omega_best,
        100 * rms_central[i_best].item(),
        xerr=[
            [max(0.0, omega_best - omega_q[0].item())],
            [max(0.0, omega_q[2].item() - omega_best)],
        ],
        fmt="o",
        color="red",
        markersize=7,
        capsize=4,
        elinewidth=2,
        zorder=5,
    )

    ax.axvline(
        0.5,
        color="gray",
        linestyle=":",
        linewidth=1.5,
    )

    omega_label = (
        rf"$\omega_{{\rm best}}={omega_best:.2f}"
        rf"^{{+{omega_q[2].item() - omega_best:.2f}}}"
        rf"_{{-{omega_best - omega_q[0].item():.2f}}}$"
    )

    ax.text(
        0.5,
        0.97,
        omega_label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=12,
        color="black",
        # the dotted omega = 0.5 line runs under the label
        bbox=dict(facecolor="white", edgecolor="none", pad=1.0),
        zorder=6,
    )

    ax.set_xlabel(r"$\omega$", fontsize=12, labelpad=1)
    ax.set_ylabel("rms rel. res. (%)", fontsize=11, labelpad=3)
    ax.tick_params(axis="both", labelsize=10)


# ============================================================
# (c), (d) scaling collapse with the converged runs
#
# All curves from DATA/DATA_STABLE (20 converged runs each). 1.04 reaches x ~ 1.8 at T_CUT_CD, the same x range as (c),
# so (d) also covers the plateau of F.
# All curves are cut at the same time T_CUT_CD.
# ============================================================

T_CUT_CD = 40000.0

# all from DATA_STABLE/ (below); figureA.py leaves 0.985 and 1.015
# out of (a) through its alpha windows
# 2026-11-02: delta = 0.045 (0.955, 1.045) added to (c), (d)
ALPHAS_C = [0.955, 0.96, 0.965, 0.97, 0.975, 0.98, 0.985]
ALPHAS_D = [1.015, 1.02, 1.025, 1.03, 1.035, 1.04, 1.045]

stable = {}

# DATA/DATA_STABLE/ (see its README.md for the criterion and the source of
# every run): 20 independent runs per alpha, all with the same strict
# stopping criterion, no repeated seed. Same data as (a) and A_-, A_+.
for f in glob.glob("DATA/DATA_STABLE/statistics_*.pt"):

    data = torch.load(
        f,
        map_location="cpu",
        weights_only=True,
    )

    stable[round(float(data["alpha"]), 4)] = data


plot_b_ratio()


# ------------------------------------------------------------
# (c), (d) share one style per delta = |alpha - 1|: the same delta
# has the same colour and marker in both panels, and one legend
# below the figure (outside the axes) lists the deltas and F.
# ------------------------------------------------------------

DELTAS = [0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045]

# no red: red is the theory curve F
DELTA_COLORS = ["C0", "C1", "C2", "C9", "C4", "C5", "C7"]


def delta_style(alpha):

    j = DELTAS.index(round(abs(1.0 - alpha), 4))

    return DELTA_COLORS[j], MARKERS[j % len(MARKERS)]


# ------------------------------------------------------------
# inset of (c), (d): the raw eps_g(t) of the same runs, before the
# collapse, over the same times t <= T_CUT_CD, with the symbols of
# the main panel. [x0, y0, width, height] in axes fractions: the
# lower right, below the rising curves (the legend is outside)
# ------------------------------------------------------------

INSET_CD_BOUNDS = [0.36, 0.16, 0.55, 0.50]

# data points per alpha in the inset (fewer than in the main panel)
N_POINTS_INSET = 12


def plot_raw_inset(ax, alphas):

    inset = ax.inset_axes(INSET_CD_BOUNDS)

    for alpha in alphas:

        if round(alpha, 4) not in stable:
            continue

        color, marker = delta_style(alpha)

        data = stable[round(alpha, 4)]

        t = torch.as_tensor(data["time"], dtype=torch.float64)
        eg = torch.as_tensor(data["eg_mean"], dtype=torch.float64)

        # same error bars as the main panel: standard error over runs
        eg_sem = (
            torch.as_tensor(data["eg_std"], dtype=torch.float64)
            / math.sqrt(int(data["num_runs"]))
        )

        keep = t <= T_CUT_CD + 1e-9
        t, eg, eg_sem = t[keep], eg[keep], eg_sem[keep]

        idx = torch.arange(0, len(t), max(1, len(t) // N_POINTS_INSET))

        inset.errorbar(
            t[idx] / 1e4,
            eg[idx],
            yerr=eg_sem[idx],
            fmt=marker,
            linestyle="none",
            color=color,
            markersize=4.0,
            markerfacecolor="none",
            capsize=1.5,
            elinewidth=1.0,
        )

    inset.set_xlim(0.0, T_CUT_CD / 1e4)
    inset.set_ylim(bottom=0.0)

    inset.set_xlabel(r"$t\ (\times 10^4)$", fontsize=13, labelpad=1)
    inset.set_ylabel(r"$\epsilon_g(t)$", fontsize=13, labelpad=2)
    inset.tick_params(axis="both", labelsize=11)


def plot_collapse_cd(ax, alphas, branch):

    # branch "-": (c), alpha < 1, A_-; "+": (d), alpha > 1, A_+
    A = ns_c["A_MINUS"] if branch == "-" else ns_c["A_PLUS"]
    s = ns_c["S_MINUS"] if branch == "-" else ns_c["S_PLUS"]

    for alpha in alphas:

        # skipped while an alpha has no data (e.g. 1.035, archived
        # 2026-10-14 until run_rfm_1035x20.py finishes); the style is
        # fixed by delta, so the other alphas keep theirs
        if round(alpha, 4) not in stable:
            print(f"(c)/(d): no data for alpha = {alpha}, skipped")
            continue

        color, marker = delta_style(alpha)

        data = stable[round(alpha, 4)]

        x, y, yerr = collapse_variables(data, A=A, s=s)

        t = torch.as_tensor(
            data["time"],
            dtype=torch.float64,
        )

        keep = t <= T_CUT_CD + 1e-9

        x, y, yerr = x[keep], y[keep], yerr[keep]

        idx = torch.arange(
            0,
            len(x),
            max(1, len(x) // ns_c["N_ERRORBARS"]),
        )

        ax.errorbar(
            x[idx],
            y[idx],
            yerr=yerr[idx],
            fmt=marker,
            linestyle="none",
            color=color,
            markersize=4.5,
            markerfacecolor="none",
            capsize=2,
            label=rf"${abs(1.0 - alpha):.3f}$",
        )

    x_theory = torch.linspace(
        0.0,
        ax.get_xlim()[1],
        2500,
        dtype=torch.float64,
    )

    # 68% band of the theory curve from the uncertainty of A and s.
    # The data are plotted with the central A, s; with other values
    # (A_i, s_i) the theory delta eps_g / A = F(s kappa delta^2 gamma t/4)
    # reads y = (A_i / A) F((s_i / s) x) in these coordinates. One
    # curve per bootstrap resample of figureC.S_BOOT (A_i and s_i from
    # the same resample), 16%-84% at every x.
    a_ratio = ns_c["S_BOOT"]["A" + branch] / A
    s_ratio = ns_c["S_BOOT"]["s" + branch] / s

    y_boot = a_ratio[:, None] * scaling_function(
        s_ratio[:, None] * x_theory[None, :]
    )

    band = torch.quantile(
        y_boot,
        torch.tensor([0.16, 0.84], dtype=torch.float64),
        dim=0,
    )

    ax.fill_between(
        x_theory,
        band[0],
        band[1],
        color="red",
        alpha=0.3,
        linewidth=0,
        zorder=29,
    )

    ax.plot(
        x_theory,
        scaling_function(x_theory),
        color="red",
        # thin enough for the 68% band around it to show
        linewidth=1.8,
        label=r"$\mathcal{F}(u)$",
        zorder=30,
    )

    # A from (a), B_{alpha=1} from (b) and s are given in the caption;
    # print them (68% interval of the joint bootstrap over runs,
    # figureC.S_BOOT) so the caption can be checked against the data
    a_plus, a_minus = ns_c["boot_err"]("A" + branch)
    b_plus, b_minus = ns_c["boot_err"]("B")
    s_plus, s_minus = ns_c["boot_err"]("s" + branch)

    print(
        f"({'c' if branch == '-' else 'd'}) "
        f"A_{branch} = {A:.3f} +{a_plus:.3f} -{a_minus:.3f} | "
        f"B_alpha=1 = {ns_c['B_ALPHA1']:.4f} +{b_plus:.4f} -{b_minus:.4f} | "
        f"s_{branch} = {s:.3f} +{s_plus:.3f} -{s_minus:.3f}"
    )

    plot_raw_inset(ax, alphas)


plot_collapse_cd(ax_c, ALPHAS_C, "-")
plot_collapse_cd(ax_d, ALPHAS_D, "+")

ax_c.set_xlabel(r"$u=\dfrac{\kappa(1-\alpha)^2\gamma t}{4g_-}$")
ax_c.set_ylabel(r"$\dfrac{(1-\alpha)\epsilon_g(t)}{D_-}$")
ax_c.set_title(r"(c) $\alpha<1$", loc="left")

ax_d.set_xlabel(r"$u=\dfrac{\kappa(\alpha-1)^2\gamma t}{4g_+}$")
ax_d.set_ylabel(r"$\dfrac{(\alpha-1)\epsilon_g(t)}{D_+}$")
ax_d.set_title(r"(d) $\alpha>1$", loc="left")

# one legend for (c) and (d), to the right of the second row: the
# deltas in increasing order (same symbols in both panels), then F
handles, labels = ax_c.get_legend_handles_labels()
is_theory = ["mathcal{F}" in label for label in labels]
order = sorted(
    (k for k in range(len(labels)) if not is_theory[k]),
    key=lambda k: float(labels[k].strip("$")),
) + [k for k in range(len(labels)) if is_theory[k]]


# ============================================================
# FINAL
# ============================================================

plt.tight_layout()

legend_cd = fig.legend(
    [handles[k] for k in order],
    [labels[k] for k in order],
    loc="center right",
    bbox_to_anchor=(1.0, 0.5),
    ncol=1,
    frameon=False,
    title=r"$|ϵ|=|1-\alpha|$",
    title_fontsize=FONT_SIZE,
    handletextpad=0.4,
    # title flush with the left edge of the entries
    alignment="left",
)

# all text of the figure scaled by FONT_SCALE: figureA.py and
# figureC.py fix their own sizes (FONT_SIZE = 15, insets 10-13), so
# scale everything at the end, which keeps their relative sizes.
# Tick labels are regenerated at every draw from the tick parameters,
# so they are scaled through tick_params, everything else directly.
fig.canvas.draw()

tick_texts = set()

for ax_any in fig.axes:
    for axis in (ax_any.xaxis, ax_any.yaxis):
        ticklabels = axis.get_ticklabels()
        tick_texts.update(id(t) for t in ticklabels)
        if ticklabels:
            axis.set_tick_params(
                labelsize=ticklabels[0].get_fontsize() * FONT_SCALE
            )

# the framed parameter block of (a) keeps its size: figureA.py makes
# it small on purpose so it stays clear of the alpha < 1 points
framed_a = {id(t) for t in ax_a.texts if t.get_bbox_patch() is not None}

for text in fig.findobj(matplotlib.text.Text):
    if id(text) not in tick_texts and id(text) not in framed_a:
        text.set_fontsize(text.get_fontsize() * FONT_SCALE)

# panel titles, label and description, larger than the rest
PANEL_LABEL_SIZE = 24

for ax_any, title in (
    (ax_a, "(a)"),
    (ax_b, r"(b) $\alpha=1$"),
    (ax_c, r"(c) $\alpha<1$"),
    (ax_d, r"(d) $\alpha>1$"),
):
    ax_any.set_title(title, loc="left", fontsize=PANEL_LABEL_SIZE)

# make room for the legend by widening the figure by its width: all
# four panels keep the size they have without the legend, and the
# two rows stay aligned. The legend sits in the added strip, centred
# on the second row.
fig.canvas.draw()

legend_w_in = legend_cd.get_window_extent().width / fig.dpi + 0.15

width_in, height_in = fig.get_size_inches()

fig.set_size_inches(width_in + legend_w_in, height_in)

plt.tight_layout(rect=(0.0, 0.0, width_in / (width_in + legend_w_in), 1.0))

pos_c = ax_c.get_position()

legend_cd.set_bbox_to_anchor((1.0, 0.5 * (pos_c.y0 + pos_c.y1)))

fig.savefig(f"{OUTPUT}.pdf")
fig.savefig(f"{OUTPUT}.png", dpi=150)

plt.show()

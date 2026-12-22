import os
import glob
import torch


# ============================================================
# Stability analysis
# ============================================================

def stability_metrics(
    data,
    tail_fraction=0.20,
):
    """
    Analyze convergence using the final tail_fraction of eg_mean.

    Returns
    -------
    drift_pct
        Relative difference between the mean of the first and
        second halves of the tail.

    tail_change_pct
        Relative change across the whole tail inferred from
        the linear slope.

    norm_slope
        |d epsilon_g / dt| / mean(epsilon_g)
    """

    t = data["time"].double()
    eg = data["eg_mean"].double()

    n_tail = max(
        10,
        int(len(eg) * tail_fraction),
    )

    t_tail = t[-n_tail:]
    eg_tail = eg[-n_tail:]


    # --------------------------------------------------------
    # Mean level in the tail
    # --------------------------------------------------------

    eg_scale = abs(
        eg_tail.mean().item()
    ) + 1e-15


    # --------------------------------------------------------
    # Linear slope over the tail
    # --------------------------------------------------------

    t_centered = (
        t_tail - t_tail.mean()
    )

    eg_centered = (
        eg_tail - eg_tail.mean()
    )

    slope = (
        torch.sum(
            t_centered * eg_centered
        )
        /
        torch.sum(
            t_centered**2
        )
    ).item()


    # normalized slope
    norm_slope = (
        abs(slope)
        / eg_scale
    )


    # --------------------------------------------------------
    # Change predicted over the whole tail
    # --------------------------------------------------------

    tail_duration = (
        t_tail[-1]
        - t_tail[0]
    ).item()

    tail_change_pct = (
        norm_slope
        * tail_duration
        * 100.0
    )


    # --------------------------------------------------------
    # Drift between first and second halves of tail
    # --------------------------------------------------------

    mid = (
        len(eg_tail) // 2
    )

    early_mean = (
        eg_tail[:mid]
        .mean()
        .item()
    )

    late_mean = (
        eg_tail[mid:]
        .mean()
        .item()
    )

    drift_pct = (
        abs(
            late_mean
            - early_mean
        )
        / eg_scale
        * 100.0
    )


    return {
        "drift_pct": drift_pct,
        "tail_change_pct": tail_change_pct,
        "norm_slope": norm_slope,
    }


# ============================================================
# Load ONLY stable data within requested alpha windows
# ============================================================

def load_stable_data(
    data_dirs,
    alpha_below_min,
    alpha_above_max,
    alpha_c=1.0,
    alpha_above_min=None,
    alpha_below_max=None,
    tail_fraction=0.20,

    # stability thresholds
    max_drift_pct=0.50,
    max_tail_change_pct=0.50,
    max_norm_slope=1e-6,

    verbose=True,
):
    """
    Load statistics files satisfying BOTH:

    1. convergence/stability criterion

    2. alpha window:
           alpha < alpha_c:
               alpha > alpha_below_min
               alpha < alpha_below_max (if given)

           alpha > alpha_c:
               alpha < alpha_above_max
               alpha > alpha_above_min (if given)

    The inequalities are strict, as requested.

    Returns
    -------
    data_steady
        List of stable statistics dictionaries.

    stable_below
        Stable alpha values below alpha_c.

    stable_above
        Stable alpha values above alpha_c.

    report
        Stability information for all tested points.
    """

    files = [
        f
        for data_dir in data_dirs
        for f in glob.glob(
            os.path.join(
                data_dir,
                "statistics_*.pt",
            )
        )
    ]

    if len(files) == 0:
        raise RuntimeError(
            f"No statistics_*.pt files found in {data_dirs}"
        )


    # --------------------------------------------------------
    # Load and sort
    # --------------------------------------------------------

    all_data_local = []

    for f in files:

        data = torch.load(
            f,
            map_location="cpu",
            weights_only=True,
        )

        all_data_local.append(
            data
        )


    all_data_local = sorted(
        all_data_local,
        key=lambda x:
            float(x["alpha"]),
    )


    # --------------------------------------------------------
    # Stability selection
    # --------------------------------------------------------

    data_steady = []

    stable_below = []
    stable_above = []

    report = []


    for data in all_data_local:

        alpha = float(
            data["alpha"]
        )


        # ====================================================
        # First apply alpha window
        # ====================================================

        if alpha < alpha_c:

            in_window = (
                alpha
                > alpha_below_min
            ) and (
                alpha_below_max is None
                or alpha < alpha_below_max
            )

        elif alpha > alpha_c:

            in_window = (
                alpha
                < alpha_above_max
            ) and (
                alpha_above_min is None
                or alpha > alpha_above_min
            )

        else:

            # exactly alpha = alpha_c
            continue


        if not in_window:
            continue


        # ====================================================
        # Compute convergence metrics
        # ====================================================

        metrics = stability_metrics(
            data,
            tail_fraction=tail_fraction,
        )


        stable = (
            metrics["drift_pct"]
            <= max_drift_pct
            and
            metrics["tail_change_pct"]
            <= max_tail_change_pct
            and
            metrics["norm_slope"]
            <= max_norm_slope
        )


        report.append({
            "alpha": alpha,
            "stable": stable,
            **metrics,
        })


        # ====================================================
        # Keep only converged data
        # ====================================================

        if stable:

            data_steady.append(
                data
            )

            if alpha < alpha_c:

                stable_below.append(
                    alpha
                )

            else:

                stable_above.append(
                    alpha
                )


    # --------------------------------------------------------
    # Sort outputs
    # --------------------------------------------------------

    data_steady = sorted(
        data_steady,
        key=lambda x:
            float(x["alpha"]),
    )

    stable_below = sorted(
        stable_below
    )

    stable_above = sorted(
        stable_above
    )


    # --------------------------------------------------------
    # Print report
    # --------------------------------------------------------

    if verbose:

        print(
            "\n========================================"
        )
        print(
            "Stability report"
        )
        print(
            "========================================"
        )

        for r in report:

            status = (
                "STABLE"
                if r["stable"]
                else "NOT STABLE"
            )

            print(
                f"alpha={r['alpha']:.4f} | "
                f"drift={r['drift_pct']:.3f}% | "
                f"tail change={r['tail_change_pct']:.3f}% | "
                f"norm slope={r['norm_slope']:.3e} | "
                f"{status}"
            )


        print(
            "\nStable alpha < 1:"
        )

        print(
            stable_below
        )


        print(
            "\nStable alpha > 1:"
        )

        print(
            stable_above
        )


        print(
            "\nNumber of stable curves:",
            len(data_steady),
        )


    return (
        data_steady,
        stable_below,
        stable_above,
        report,
    )

# DATA/DATA_STABLE/ (see its README.md): 20 independent runs per alpha,
# all with the strict criterion
# (tol 2e-4, window 20000, T_MIN 1e5), no repeated seed; the same
# data as figure_2x2 (c), (d). Sources of each alpha: see the
# comment at the stable dict in figure_2x2.py. (Before 2026-10-15:
# 10 runs from Stable/ and data_rfm_below/; 1.035 then was the
# lenient run_rfm_long.py data.)
DATA_DIRS = ["DATA/DATA_STABLE/"]


# ============================================================
# Windows where the background B of
#
#     eps = A |alpha - alpha_c|^{-p} + B
#
# can be neglected. A pure power-law fit then gives
#
#     p_eff = A / (A + B |delta|),
#
# so the bias in p is ~ (B/A) |delta|. From the full-range
# fit, B/A = 0.31 (alpha < 1) and 1.38 (alpha > 1), i.e. the
# asymptotic region is ~4x narrower above alpha_c:
#
#     alpha < 1 : bias <= 5% for alpha >= 0.83
#     alpha > 1 : bias <= 5% for alpha <= 1.04
#
# The two branches use the same distances |1 - alpha| =
# 0.020, 0.025, ..., 0.045:
#
#     alpha < 1 : 0.955 - 0.98  (data_rfm_below/)
#     alpha > 1 : 1.02  - 1.045 (Stable/)
#
# 1.015 and 0.985 (also in DATA_STABLE/) are left out by
# the windows (alpha_above_min, alpha_below_max);
# 1.05 is converged but excluded: its bias (~6%) lowers p by
# ~0.03.
# ============================================================

(
    data_steady,
    STABLE_BELOW,
    STABLE_ABOVE,
    stability_report,
) = load_stable_data(

    data_dirs=DATA_DIRS,

    alpha_below_min=0.95,
    alpha_below_max=0.981,
    alpha_above_min=1.016,
    alpha_above_max=1.046,

    alpha_c=1.0,

    max_drift_pct=0.50,
    max_tail_change_pct=0.50,
    max_norm_slope=1e-6,
)
import math
import torch
import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

# scan p = 0.600, 0.602, ..., 1.400
# (wide enough that bootstrap minima never sit on the edge)
P_SCAN = torch.linspace(
    0.60,
    1.40,
    401,
    dtype=torch.float64,
)

# Bootstrap over independent runs
N_BOOT = 5000
BOOT_SEED = 12345

# Error bar type:
# "std" = run-to-run standard deviation
# "sem" = standard error of the mean
ERROR_MODE = "std"


# ============================================================
# epsilon_g^infinity + uncertainty
#
# eps_g^inf of one run: mean of its eg over its last EG_INF_WINDOWS
# stability windows (2 x 20000 time units), the stretch the strict
# stopping criterion has checked to be flat. eps_g^inf of an alpha:
# mean over its runs; error: run-to-run std (or SEM). (Before
# 2026-10-27: last 20% of the run-averaged curve; p_best, alpha_c
# and A change by < 1e-3.)
# ============================================================

STABLE_WINDOW = 20000.0
EG_INF_WINDOWS = 2


def run_eg_inf(run):

    eg = torch.as_tensor(run["eg"], dtype=torch.float64).flatten()
    t = torch.as_tensor(run["time"], dtype=torch.float64).flatten()

    n = int(round(EG_INF_WINDOWS * STABLE_WINDOW / (t[1] - t[0]).item()))

    return eg[-n:].mean().item()


_RUNS_EG_INF = {}


def all_runs_eg_inf(data_dirs):
    """
    eps_g^inf of every run in data_dirs, per alpha (cached).
    """

    key = tuple(data_dirs)

    if key not in _RUNS_EG_INF:

        runs = {}

        for f in sorted(
            f
            for data_dir in data_dirs
            for f in glob.glob(os.path.join(data_dir, "run_*.pt"))
        ):

            run = torch.load(f, map_location="cpu", weights_only=True)

            runs.setdefault(
                round(float(run["alpha"]), 4), []
            ).append(run_eg_inf(run))

        _RUNS_EG_INF[key] = {
            alpha: torch.tensor(values, dtype=torch.float64)
            for alpha, values in runs.items()
        }

    return _RUNS_EG_INF[key]


def steady_state_error(
    data,
    data_dirs=None,
    error_mode=ERROR_MODE,
):

    values = all_runs_eg_inf(
        DATA_DIRS if data_dirs is None else data_dirs
    )[round(float(data["alpha"]), 4)]

    eg_inf = values.mean().item()

    # run-to-run spread
    eg_inf_err = values.std().item()

    # optional standard error
    if error_mode == "sem":

        eg_inf_err = (
            eg_inf_err
            / math.sqrt(len(values))
        )

    return (
        eg_inf,
        eg_inf_err,
    )


# ============================================================
# For fixed p:
#
# Z = epsilon_inf^(-1/p)
#
# Fit:
#
# Z = m alpha + b
#
# alpha_c = -b/m
# ============================================================

def fit_branch(
    data_steady,
    selected_alphas,
    p,
):

    alphas = []
    zvals = []
    zerrs = []


    for data in data_steady:

        alpha = float(
            data["alpha"]
        )

        if not any(
            abs(alpha - a) < 1e-8
            for a in selected_alphas
        ):
            continue


        # ----------------------------------------------------
        # epsilon_g^infinity
        # ----------------------------------------------------

        eg_inf, eg_inf_err = steady_state_error(
            data
        )


        # ----------------------------------------------------
        # transformed observable
        # ----------------------------------------------------

        z = (
            eg_inf
            ** (-1.0 / p)
        )


        # ----------------------------------------------------
        # propagate uncertainty:
        #
        # z = epsilon^(-1/p)
        #
        # |dz/d epsilon|
        # =
        # (1/p) epsilon^(-1/p - 1)
        # ----------------------------------------------------

        zerr = (
            (1.0 / p)
            * eg_inf
            ** (-1.0 / p - 1.0)
            * eg_inf_err
        )


        alphas.append(
            alpha
        )

        zvals.append(
            z
        )

        zerrs.append(
            zerr
        )


    # ========================================================
    # tensors
    # ========================================================

    alpha = torch.tensor(
        alphas,
        dtype=torch.float64,
    )

    zvals = torch.tensor(
        zvals,
        dtype=torch.float64,
    )

    zerrs = torch.tensor(
        zerrs,
        dtype=torch.float64,
    )


    # sort by alpha
    order = torch.argsort(
        alpha
    )

    alpha = alpha[order]
    zvals = zvals[order]
    zerrs = zerrs[order]


    # ========================================================
    # linear fit
    #
    # Z = m alpha + b
    # ========================================================

    X = torch.stack(
        [
            alpha,
            torch.ones_like(alpha),
        ],
        dim=1,
    )


    sol = torch.linalg.lstsq(
        X,
        zvals,
    ).solution


    m = sol[0].item()
    b = sol[1].item()


    zfit = (
        m * alpha
        + b
    )


    # ========================================================
    # R^2
    # ========================================================

    ss_res = torch.sum(
        (zvals - zfit)**2
    )

    ss_tot = torch.sum(
        (zvals - zvals.mean())**2
    )


    R2 = (
        1.0
        - ss_res / ss_tot
    ).item()


    # ========================================================
    # x-axis intercept
    # ========================================================

    alpha_c = (
        -b / m
    )


    return {

        "alpha": alpha,

        "z": zvals,

        "zerr": zerrs,

        "m": m,

        "b": b,

        "R2": R2,

        "alpha_c": alpha_c,

    }


# ============================================================
# SCAN p
# ============================================================

scan_results = []


for p_tensor in P_SCAN:

    p = p_tensor.item()


    below = fit_branch(
        data_steady,
        STABLE_BELOW,
        p,
    )


    above = fit_branch(
        data_steady,
        STABLE_ABOVE,
        p,
    )


    alpha_c_minus = (
        below["alpha_c"]
    )

    alpha_c_plus = (
        above["alpha_c"]
    )


    diff = abs(
        alpha_c_plus
        - alpha_c_minus
    )


    scan_results.append({

        "p": p,

        "alpha_c_minus":
            alpha_c_minus,

        "alpha_c_plus":
            alpha_c_plus,

        "diff":
            diff,

        "R2_minus":
            below["R2"],

        "R2_plus":
            above["R2"],

    })


# ============================================================
# FIND p_best
# ============================================================

best_result = min(
    scan_results,
    key=lambda x:
        x["diff"],
)


p_best = (
    best_result["p"]
)


alpha_c_minus_best = (
    best_result[
        "alpha_c_minus"
    ]
)


alpha_c_plus_best = (
    best_result[
        "alpha_c_plus"
    ]
)


diff_best = (
    best_result["diff"]
)


alpha_c_best = (
    0.5
    * (
        alpha_c_minus_best
        + alpha_c_plus_best
    )
)


print(
    "===================================="
)

print(
    f"p_best = "
    f"{p_best:.3f}"
)

print(
    f"alpha_c^- = "
    f"{alpha_c_minus_best:.6f}"
)

print(
    f"alpha_c^+ = "
    f"{alpha_c_plus_best:.6f}"
)

print(
    f"mean alpha_c = "
    f"{alpha_c_best:.6f}"
)

print(
    f"|alpha_c^+ - alpha_c^-| = "
    f"{diff_best:.6f}"
)

print(
    f"R2^- = "
    f"{best_result['R2_minus']:.6f}"
)

print(
    f"R2^+ = "
    f"{best_result['R2_plus']:.6f}"
)

print(
    "===================================="
)


# ============================================================
# BOOTSTRAP OVER INDEPENDENT RUNS
#
# For each alpha, resample its runs with replacement, recompute
# epsilon_g^infinity as the mean of the resampled runs, and redo the
# alpha_c^- = alpha_c^+ crossing. Only resamples with an actual
# sign change of alpha_c^+ - alpha_c^- are kept.
# ============================================================

def load_run_eg_inf(
    data_dirs,
    selected_alphas,
):
    """
    epsilon_g^infinity of every individual run (run_eg_inf),
    per alpha.
    """

    runs = all_runs_eg_inf(data_dirs)

    return {
        round(a, 4): runs.get(
            round(a, 4),
            torch.zeros(0, dtype=torch.float64),
        )
        for a in selected_alphas
    }


def alpha_c_vs_p(
    alpha,
    eg_inf,
    p_grid,
):
    """
    x-intercept of the linear fit of eg_inf^{-1/p} vs alpha,
    for every p in p_grid at once.
    """

    Z = eg_inf[None, :] ** (
        -1.0 / p_grid[:, None]
    )

    x_centered = alpha - alpha.mean()

    slope = (
        torch.sum(
            Z * x_centered[None, :],
            dim=1,
        )
        / torch.sum(x_centered**2)
    )

    intercept = (
        Z.mean(dim=1)
        - slope * alpha.mean()
    )

    return -intercept / slope


def crossing(
    alpha_below,
    eg_below,
    alpha_above,
    eg_above,
    p_grid,
):
    """
    p where alpha_c^+ - alpha_c^- changes sign (linearly
    interpolated), and alpha_c there. None if no crossing.
    """

    ac_minus = alpha_c_vs_p(
        alpha_below,
        eg_below,
        p_grid,
    )

    ac_plus = alpha_c_vs_p(
        alpha_above,
        eg_above,
        p_grid,
    )

    diff = ac_plus - ac_minus

    sign_change = torch.nonzero(
        torch.sign(diff[:-1])
        != torch.sign(diff[1:])
    ).flatten()

    if len(sign_change) == 0:
        return None

    i = sign_change[0].item()

    w = (
        diff[i]
        / (diff[i] - diff[i + 1])
    ).item()

    p_cross = (
        p_grid[i]
        + w * (p_grid[i + 1] - p_grid[i])
    ).item()

    ac_cross = (
        0.5
        * (
            (1 - w) * (ac_minus[i] + ac_plus[i])
            + w * (ac_minus[i + 1] + ac_plus[i + 1])
        )
    ).item()

    return p_cross, ac_cross


runs_by_alpha = load_run_eg_inf(
    DATA_DIRS,
    STABLE_BELOW + STABLE_ABOVE,
)

alpha_below_t = torch.tensor(
    STABLE_BELOW,
    dtype=torch.float64,
)

alpha_above_t = torch.tensor(
    STABLE_ABOVE,
    dtype=torch.float64,
)

boot_generator = torch.Generator().manual_seed(
    BOOT_SEED
)

p_boot = []
alpha_c_boot = []

# every resample is kept for the figure error bars
eg_below_boot = []
eg_above_boot = []

for _ in range(N_BOOT):

    eg_resampled = {}

    for alpha, values in runs_by_alpha.items():

        idx = torch.randint(
            len(values),
            (len(values),),
            generator=boot_generator,
        )

        eg_resampled[alpha] = values[idx].mean()

    eg_below = torch.stack(
        [eg_resampled[round(a, 4)] for a in STABLE_BELOW]
    )

    eg_above = torch.stack(
        [eg_resampled[round(a, 4)] for a in STABLE_ABOVE]
    )

    eg_below_boot.append(eg_below)
    eg_above_boot.append(eg_above)

    result = crossing(
        alpha_below_t,
        eg_below,
        alpha_above_t,
        eg_above,
        P_SCAN,
    )

    if result is not None:
        p_boot.append(result[0])
        alpha_c_boot.append(result[1])

eg_below_boot = torch.stack(eg_below_boot)
eg_above_boot = torch.stack(eg_above_boot)

p_boot = torch.tensor(
    p_boot,
    dtype=torch.float64,
)

alpha_c_boot = torch.tensor(
    alpha_c_boot,
    dtype=torch.float64,
)

QUANTILES = torch.tensor(
    [0.025, 0.16, 0.50, 0.84, 0.975],
    dtype=torch.float64,
)

p_q = torch.quantile(p_boot, QUANTILES)
alpha_c_q = torch.quantile(alpha_c_boot, QUANTILES)

# 68% interval as asymmetric error bars around the median
p_err_minus = (p_q[2] - p_q[1]).item()
p_err_plus = (p_q[3] - p_q[2]).item()
alpha_c_err_minus = (alpha_c_q[2] - alpha_c_q[1]).item()
alpha_c_err_plus = (alpha_c_q[3] - alpha_c_q[2]).item()

print(
    f"\nBootstrap: {len(p_boot)}/{N_BOOT} resamples "
    f"with a crossing"
)

for name, q in [("p", p_q), ("alpha_c", alpha_c_q)]:

    print(
        f"{name:8s} median = {q[2]:.4f} | "
        f"68% = [{q[1]:.4f}, {q[3]:.4f}] | "
        f"95% = [{q[0]:.4f}, {q[4]:.4f}]"
    )

print(
    f"p       = {p_q[2]:.3f} "
    f"+{p_err_plus:.3f} -{p_err_minus:.3f}"
)

print(
    f"alpha_c = {alpha_c_q[2]:.4f} "
    f"+{alpha_c_err_plus:.4f} -{alpha_c_err_minus:.4f}"
)

print(
    "===================================="
)


# ============================================================
# p_best for the figure
#
# Interpolated crossing on the central data (same crossing()
# as in the bootstrap; p = 1.0012 here), rounded to the 0.02
# grid of the inset -> p_best = 1.00. The rounding (< 0.002)
# is ~10x smaller than the bootstrap error of p.
# ============================================================

def eg_central(selected_alphas):

    return torch.tensor(
        [
            steady_state_error(data)[0]
            for data in data_steady
            if any(
                abs(float(data["alpha"]) - a) < 1e-8
                for a in selected_alphas
            )
        ],
        dtype=torch.float64,
    )


p_cross_central, _ = crossing(
    alpha_below_t,
    eg_central(STABLE_BELOW),
    alpha_above_t,
    eg_central(STABLE_ABOVE),
    P_SCAN,
)

p_best = round(
    p_cross_central,
    2,
)

print(
    f"interpolated crossing p = {p_cross_central:.4f} "
    f"-> p_best = {p_best:.2f}"
)


# ============================================================
# Refit using p_best
# ============================================================

below_best = fit_branch(
    data_steady,
    STABLE_BELOW,
    p_best,
)


above_best = fit_branch(
    data_steady,
    STABLE_ABOVE,
    p_best,
)

alpha_c_minus_best = below_best["alpha_c"]
alpha_c_plus_best = above_best["alpha_c"]

alpha_c_best = 0.5 * (
    alpha_c_minus_best
    + alpha_c_plus_best
)

diff_best = abs(
    alpha_c_plus_best
    - alpha_c_minus_best
)


# ============================================================
# Bootstrap error bars for the figure
#
# points : std over resamples of eg_inf^{-1/p_best}
# alpha_c, p markers : 68% interval of the crossing
# ============================================================

zerr_below_boot = (
    eg_below_boot ** (-1.0 / p_best)
).std(dim=0)

zerr_above_boot = (
    eg_above_boot ** (-1.0 / p_best)
).std(dim=0)

# 68% intervals as error bars on the central estimates
# (clipped at 0 in case the centre lies outside the interval)
alpha_c_xerr = [
    [max(0.0, alpha_c_best - alpha_c_q[1].item())],
    [max(0.0, alpha_c_q[3].item() - alpha_c_best)],
]

p_xerr = [
    [max(0.0, p_best - p_q[1].item())],
    [max(0.0, p_q[3].item() - p_best)],
]


# ============================================================
# MAIN FIGURE
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 6)
)


# ============================================================
# alpha < 1
# ============================================================

below_plot = ax.errorbar(

    below_best["alpha"],

    below_best["z"],

    yerr=zerr_below_boot,

    fmt="o",

    linestyle="none",

    markersize=5,

    markerfacecolor="none",

    markeredgewidth=1.3,

    capsize=3,

    elinewidth=1.3,

    capthick=1.3,

    zorder=4,

    label=r"$\alpha<1$",

)


color_minus = (
    below_plot[0]
    .get_color()
)


# ============================================================
# alpha > 1
# ============================================================

above_plot = ax.errorbar(

    above_best["alpha"],

    above_best["z"],

    yerr=zerr_above_boot,

    fmt="s",

    linestyle="none",

    markersize=5,

    markerfacecolor="none",

    markeredgewidth=1.3,

    capsize=3,

    elinewidth=1.3,

    capthick=1.3,

    zorder=4,

    label=r"$\alpha>1$",

)


color_plus = (
    above_plot[0]
    .get_color()
)


# ============================================================
# LEFT FIT:
# extend to alpha_c^-
# ============================================================

xline_below = torch.linspace(

    float(
        below_best[
            "alpha"
        ].min()
    ),

    alpha_c_minus_best,

    300,

    dtype=torch.float64,

)


yline_below = (

    below_best["m"]
    * xline_below

    + below_best["b"]

)


ax.plot(

    xline_below,

    yline_below,

    "-",

    color=color_minus,

    linewidth=2.2,

    label=r"fit at $p_{\rm best}$",

)



# ============================================================
# RIGHT FIT:
# extend to alpha_c^+
# ============================================================

xline_above = torch.linspace(

    alpha_c_plus_best,

    float(
        above_best[
            "alpha"
        ].max()
    ),

    300,

    dtype=torch.float64,

)


yline_above = (

    above_best["m"]
    * xline_above

    + above_best["b"]

)


ax.plot(

    xline_above,

    yline_above,

    "-",

    color=color_plus,

    linewidth=2.2,

    label="_nolegend_",

)



# ============================================================
# Points farther from alpha_c: plotted, NOT fitted
#
# 20 strict runs each (run_rfm_far20.py, _far20b.py, _far20c.py) in
# DATA_DIRS, outside the
# fit windows. They show where eps_g^inf leaves the
# |alpha - alpha_c|^-p line (background B of eps = A/|delta| + B).
# Same z = eps^{-1/p_best} and the same kind of bootstrap error bar
# (runs resampled within each alpha, std of z) as the fitted points;
# filled markers; the fit lines are continued to them as dashed lines.
# ============================================================

# symmetric about alpha = 1: |alpha - 1| = 0.06, 0.07, 0.08, 0.10,
# 0.12, 0.15, 0.20 on both sides
FAR_ALPHAS_BELOW = [0.80, 0.85, 0.88, 0.90, 0.92, 0.93, 0.94]
FAR_ALPHAS_ABOVE = [1.06, 1.07, 1.08, 1.10, 1.12, 1.15, 1.20]

far_stats = {
    round(float(data["alpha"]), 4): data
    for data in (
        torch.load(f, map_location="cpu", weights_only=True)
        for data_dir in DATA_DIRS
        for f in glob.glob(os.path.join(data_dir, "statistics_*.pt"))
    )
    if round(float(data["alpha"]), 4)
    in FAR_ALPHAS_BELOW + FAR_ALPHAS_ABOVE
}

far_runs = load_run_eg_inf(
    DATA_DIRS,
    FAR_ALPHAS_BELOW + FAR_ALPHAS_ABOVE,
)

# own generator: the resamples of the fitted points stay unchanged
far_generator = torch.Generator().manual_seed(BOOT_SEED + 1)


def far_points(alphas):

    alphas = [a for a in alphas if round(a, 4) in far_stats]

    z = torch.tensor(
        [
            steady_state_error(far_stats[round(a, 4)])[0] ** (-1.0 / p_best)
            for a in alphas
        ],
        dtype=torch.float64,
    )

    zerr = []

    for a in alphas:

        values = far_runs[round(a, 4)]

        idx = torch.randint(
            len(values),
            (N_BOOT, len(values)),
            generator=far_generator,
        )

        zerr.append(
            (values[idx].mean(dim=1) ** (-1.0 / p_best)).std().item()
        )

    return alphas, z, zerr


for far_alphas, marker, color, fit, x_edge in [
    (FAR_ALPHAS_BELOW, "o", color_minus, below_best,
     float(below_best["alpha"].min())),
    (FAR_ALPHAS_ABOVE, "s", color_plus, above_best,
     float(above_best["alpha"].max())),
]:

    a_far, z_far, zerr_far = far_points(far_alphas)

    if not a_far:
        continue

    ax.errorbar(
        a_far,
        z_far,
        yerr=zerr_far,
        fmt=marker,
        linestyle="none",
        markersize=5,
        color=color,
        markerfacecolor=color,
        markeredgewidth=1.3,
        capsize=3,
        elinewidth=1.3,
        capthick=1.3,
        zorder=4,
        label="_nolegend_",
    )

    # fit line continued (dashed) from the fit window to the far points
    x_dash = torch.linspace(
        min(x_edge, min(a_far)),
        max(x_edge, max(a_far)),
        100,
        dtype=torch.float64,
    )

    ax.plot(
        x_dash,
        fit["m"] * x_dash + fit["b"],
        "--",
        color=color,
        linewidth=1.5,
        zorder=3,
        label="_nolegend_",
    )

    print(
        "far points (not fitted): "
        + ", ".join(
            f"alpha={a:.3f}: z={z:.5f} vs line {fit['m'] * a + fit['b']:.5f} "
            f"({100 * (z / (fit['m'] * a + fit['b']) - 1):+.1f}%)"
            for a, z in zip(a_far, z_far.tolist())
        )
    )


# ============================================================
# alpha_c with its bootstrap 68% interval
# ============================================================

ax.errorbar(

    alpha_c_best,

    0,

    xerr=alpha_c_xerr,

    fmt="D",

    color="black",

    markersize=6,

    capsize=4,

    elinewidth=2,

    zorder=5,

    label=r"$\alpha_c$ (bootstrap 68%)",

)


# ============================================================
# reference alpha = 1
# ============================================================

# stops below the p inset, so it is not read as p = 1 there
ax.axvline(

    1.0,

    ymax=0.50,

    color="gray",

    linestyle=":",

    linewidth=1.5,

)


ax.axhline(

    0,

    color="black",

    linewidth=1.0,

)


# ============================================================
# MAIN AXIS LABELS
# ============================================================

ax.set_xlabel(
    r"$\alpha$",
    fontsize=15,
)


ax.set_ylabel(
    r"$[\epsilon_g(\infty)]^{-1/p_{\rm best}}$",
    fontsize=15,
)


ax.tick_params(
    axis="both",
    labelsize=15,
)


# alpha_c label: drawn together with the slopes, after they are
# computed (below)


# ============================================================
# Amplitude A from the same eps_g^infinity, with the theory values
# p = 1 and alpha_c = 1 (as in the collapse of figure_2x2 (c), (d)):
#
#     1 / eps_g^infinity = |1 - alpha| / A
#
# least squares through the origin over both branches, so the
# slope is 1/A. Computed from the data, never set by hand.
# ============================================================

_delta_A = []
_z_A = []

for data in data_steady:

    alpha = float(data["alpha"])

    if not any(
        abs(alpha - a) < 1e-8
        for a in list(STABLE_BELOW) + list(STABLE_ABOVE)
    ):
        continue

    eg_inf, _ = steady_state_error(data)

    _delta_A.append(abs(1.0 - alpha))
    _z_A.append(1.0 / eg_inf)

_delta_A = torch.tensor(_delta_A, dtype=torch.float64)
_z_A = torch.tensor(_z_A, dtype=torch.float64)

SLOPE_INV_A = (
    torch.sum(_z_A * _delta_A)
    / torch.sum(_delta_A**2)
).item()

A_FROM_SLOPE = 1.0 / SLOPE_INV_A

print(
    f"A from panel (a), p = 1, alpha_c = 1: slope 1/A = "
    f"{SLOPE_INV_A:.4f} -> A = {A_FROM_SLOPE:.4f}"
)

# Same 1 / eps_g^infinity, p = 1 and alpha_c = 1, but each branch
# on its own: least squares through (alpha = 1, 0), so
# 1 / eps_g^infinity = s_pm (alpha - 1) and A_pm = 1 / |s_pm|.
def slope_theory(selected_alphas):

    x = []
    z = []

    for data in data_steady:

        alpha = float(data["alpha"])

        if not any(
            abs(alpha - a) < 1e-8
            for a in selected_alphas
        ):
            continue

        x.append(alpha - 1.0)
        z.append(1.0 / steady_state_error(data)[0])

    x = torch.tensor(x, dtype=torch.float64)
    z = torch.tensor(z, dtype=torch.float64)

    return (torch.sum(z * x) / torch.sum(x**2)).item()


SLOPE_P1_BELOW = slope_theory(STABLE_BELOW)
SLOPE_P1_ABOVE = slope_theory(STABLE_ABOVE)

print(
    f"p = 1, alpha_c = 1 per branch: slope_- = {SLOPE_P1_BELOW:+.4f}, "
    f"slope_+ = {SLOPE_P1_ABOVE:+.4f}"
)

# A_pm = 1 / |slope_pm|, used by figure_2x2 (c) (A_-) and (d) (A_+)
A_MINUS = 1.0 / abs(SLOPE_P1_BELOW)
A_PLUS = 1.0 / abs(SLOPE_P1_ABOVE)


# Statistical error of slope_pm: the same through-origin fit applied
# to the N_BOOT bootstrap resamples of eps_g^infinity already used for
# p and alpha_c (runs resampled within every alpha), so all errors of
# panel (a) come from the same resamples. 68% interval (16%-84%) as
# asymmetric error bars on the central slope. Statistical only: p = 1
# and alpha_c = 1 are fixed, no background term.
def slope_theory_boot(selected_alphas, eg_boot):

    x = torch.tensor(
        [a - 1.0 for a in selected_alphas],
        dtype=torch.float64,
    )

    z = 1.0 / eg_boot

    slopes = (z * x).sum(dim=1) / torch.sum(x**2)

    q = torch.quantile(
        slopes,
        torch.tensor([0.16, 0.50, 0.84], dtype=torch.float64),
    )

    return (q[2] - q[1]).item(), (q[1] - q[0]).item()


SLOPE_P1_BELOW_ERR_PLUS, SLOPE_P1_BELOW_ERR_MINUS = slope_theory_boot(
    STABLE_BELOW,
    eg_below_boot,
)
SLOPE_P1_ABOVE_ERR_PLUS, SLOPE_P1_ABOVE_ERR_MINUS = slope_theory_boot(
    STABLE_ABOVE,
    eg_above_boot,
)

print(
    f"slope_- = {SLOPE_P1_BELOW:+.4f} +{SLOPE_P1_BELOW_ERR_PLUS:.4f} "
    f"-{SLOPE_P1_BELOW_ERR_MINUS:.4f} | "
    f"slope_+ = {SLOPE_P1_ABOVE:+.4f} +{SLOPE_P1_ABOVE_ERR_PLUS:.4f} "
    f"-{SLOPE_P1_ABOVE_ERR_MINUS:.4f} (bootstrap 68%)"
)

# alpha_c (bootstrap median, 68% interval) and, below it, the slopes
# of the through-origin fits with the theory values p = 1,
# alpha_c = 1 (bootstrap 68%); one block in the empty lower-left
# corner, under the alpha < 1 branch and above the zero line
ax.text(

    0.022,

    0.08,

    (
        rf"$\alpha_c^{{\rm fit}}={alpha_c_q[2]:.4f}"
        rf"^{{+{alpha_c_err_plus:.4f}}}_{{-{alpha_c_err_minus:.4f}}}$"
        + "\n"
        # - / + : alpha < 1 / alpha > 1 branch, as alpha_c^- / alpha_c^+
        + rf"$\mathrm{{slope}}_-={SLOPE_P1_BELOW:+.3f}"
        + rf"^{{+{SLOPE_P1_BELOW_ERR_PLUS:.3f}}}"
        + rf"_{{-{SLOPE_P1_BELOW_ERR_MINUS:.3f}}}$"
        + "\n"
        + rf"$\mathrm{{slope}}_+={SLOPE_P1_ABOVE:+.3f}"
        + rf"^{{+{SLOPE_P1_ABOVE_ERR_PLUS:.3f}}}"
        + rf"_{{-{SLOPE_P1_ABOVE_ERR_MINUS:.3f}}}$"
    ),

    transform=ax.transAxes,

    # smaller than the other labels and pushed left, so the framed
    # block (white fill) stays clear of the alpha < 1 line
    fontsize=12,

    ha="left",

    va="bottom",

    bbox=dict(
        boxstyle="square,pad=0.4",
        facecolor="white",
        edgecolor="black",
        linewidth=1.0,
    ),

)


# No legend: the two branches (alpha < 1 blue, alpha > 1 orange)
# and the black diamond (alpha_c, 68% interval) are explained in
# the caption.


# ============================================================
# ZOOM INSET around alpha_c
#
# The bootstrap 68% interval of alpha_c is ~0.004 wide,
# invisible on the full scale. Placed inside the V of the two
# fits above the critical point, pointed to by an arrow from below.
# ============================================================

# switched off for the 2x2 figure (the alpha_c value and its
# interval are given in the text label)
SHOW_ZOOM_INSET = False

if SHOW_ZOOM_INSET:

    # centred horizontally on alpha_c, so the arrow below hits the
    # middle of the inset whatever the alpha windows are
    ZOOM_WIDTH = 0.22
    ZOOM_BOTTOM = 0.27

    x_lo, x_hi = ax.get_xlim()

    alpha_c_frac = (
        (alpha_c_best - x_lo)
        / (x_hi - x_lo)
    )

    ax_zoom = ax.inset_axes(
        [
            alpha_c_frac - ZOOM_WIDTH / 2,   # left
            ZOOM_BOTTOM,                     # bottom
            ZOOM_WIDTH,                      # width
            0.13,                            # height
        ]
    )

    ax_zoom.set_facecolor(
        "white"
    )

    ZOOM_HALF_WIDTH = 0.012

    for xline, yline, color, style in [
        (xline_below, yline_below, color_minus, "-"),
        (xline_above, yline_above, color_plus, "-"),
    ]:

        ax_zoom.plot(
            xline,
            yline,
            style,
            color=color,
            linewidth=1.8,
        )

    ax_zoom.errorbar(
        alpha_c_best,
        0,
        xerr=alpha_c_xerr,
        fmt="D",
        color="black",
        markersize=5,
        capsize=4,
        elinewidth=2,
        zorder=5,
    )

    ax_zoom.axvline(
        1.0,
        color="gray",
        linestyle=":",
        linewidth=1.5,
    )

    ax_zoom.axhline(
        0,
        color="black",
        linewidth=1.0,
    )

    ax_zoom.set_xlim(
        alpha_c_best - ZOOM_HALF_WIDTH,
        alpha_c_best + ZOOM_HALF_WIDTH,
    )

    ax_zoom.set_ylim(
        -0.002,
        0.009,
    )

    ax_zoom.tick_params(
        axis="both",
        labelsize=10,
    )

    ax_zoom.set_xticks(
        [0.995, 1.005]
    )

    # no y labels: on the right they would hit the alpha > 1
    # points; the black y = 0 line is the reference
    ax_zoom.set_yticks(
        []
    )

    # tick labels on top / right, so the bottom edge is free for
    # the arrow
    ax_zoom.yaxis.tick_right()
    ax_zoom.xaxis.tick_top()

    # short thick black arrow pointing straight up (inside the V of
    # the two fits) to the inset above the critical point
    ax.annotate(
        "",
        xy=(alpha_c_best, ZOOM_BOTTOM),
        xycoords=("data", "axes fraction"),
        xytext=(alpha_c_best, 0.10),
        textcoords=("data", "axes fraction"),
        arrowprops=dict(
            facecolor="black",
            edgecolor="black",
            width=5,
            headwidth=14,
            headlength=12,
            shrink=0,
        ),
        zorder=6,
    )


# ============================================================
# INSET
#
# Delta alpha_c vs p
#
# Put it in the open top of the V between the two branches,
# above the zoom inset (with symmetric windows both branches
# reach the top of the panel, so the corners are taken).
# White background prevents visual overlap.
# ============================================================

ax_inset = ax.inset_axes(
    [
        0.42,   # left
        0.60,   # bottom
        0.33,   # width
        0.33,   # height
    ]
)


ax_inset.set_facecolor(
    "white"
)


# Values for inset: discrete p = p_best + P_INSET_STEP k inside
# [P_INSET_MIN, P_INSET_MAX] (k = 0 is p_best, drawn in red below)
P_INSET_MIN = 0.90
P_INSET_MAX = 1.10
P_INSET_STEP = 0.01

k_range = [
    k
    for k in range(-100, 101)
    if P_INSET_MIN - 1e-9 <= p_best + P_INSET_STEP * k <= P_INSET_MAX + 1e-9
]

p_values = torch.tensor(
    [
        p_best + P_INSET_STEP * k
        for k in k_range
    ],
    dtype=torch.float64,
)

i_best = k_range.index(0)


diff_signed = (
    alpha_c_vs_p(alpha_above_t, eg_central(STABLE_ABOVE), p_values)
    - alpha_c_vs_p(alpha_below_t, eg_central(STABLE_BELOW), p_values)
)

diff_values = torch.abs(
    diff_signed
)


# ============================================================
# bootstrap error of alpha_c^+ - alpha_c^- at each p
#
# std over resamples of the signed difference; near p_best
# the bar reaching below 0 shows |Delta alpha_c| = 0 is within
# the statistical error
# ============================================================

diff_err = torch.stack(
    [
        alpha_c_vs_p(alpha_above_t, eg_above_boot[i], p_values)
        - alpha_c_vs_p(alpha_below_t, eg_below_boot[i], p_values)
        for i in range(N_BOOT)
    ]
).std(dim=0)


# ============================================================
# inset data points
# ============================================================

not_best = (
    torch.arange(len(p_values))
    != i_best
)

ax_inset.errorbar(

    p_values[not_best],

    diff_values[not_best],

    yerr=diff_err[not_best],

    fmt="o",

    linestyle="none",

    markersize=4,

    markerfacecolor="none",

    capsize=2,

)



# ============================================================
# p_best in red: same marker and vertical error bar as the
# other points, plus the bootstrap 68% interval of p as a
# horizontal error bar
# ============================================================

ax_inset.errorbar(

    p_best,

    diff_values[i_best].item(),

    yerr=diff_err[i_best].item(),

    xerr=p_xerr,

    fmt="o",

    linestyle="none",

    markersize=4,

    markerfacecolor="none",

    capsize=2,

    color="red",

    zorder=5,

)


ax_inset.axvline(

    p_best,

    color="red",

    linestyle=":",

    linewidth=1.5,

)


# ============================================================
# inset annotation
# ============================================================

# p_best as a title: inside the axes it would hit the points
ax_inset.text(
    0.5,
    0.95,
    (
        rf"$p_{{\rm best}}={p_best:.2f}"
        rf"^{{+{p_err_plus:.2f}}}_{{-{p_err_minus:.2f}}}$"
    ),
    transform=ax_inset.transAxes,
    fontsize=13,
    ha="center",
    va="top",
    color="black",
    bbox=dict(
        facecolor="white",
        edgecolor="none",
        pad=1.5,
    ),
    zorder=6,
)

# ============================================================
# inset labels
# ============================================================

ax_inset.set_xlabel(
    r"$p$",
    fontsize=13,
    labelpad=1,
)


ax_inset.set_ylabel(
    r"$|\alpha_c^+-\alpha_c^-|$",
    fontsize=13,
)


ax_inset.tick_params(

    axis="both",

    labelsize=12,

)

ax_inset.set_xlim(
    P_INSET_MIN - 0.01,
    P_INSET_MAX + 0.01,
)


# ============================================================
# FINAL
# ============================================================

plt.tight_layout()

plt.show()
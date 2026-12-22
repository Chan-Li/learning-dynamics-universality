import os
import glob
import math

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
import torch
import matplotlib.pyplot as plt


# ============================================================
# Theoretical scaling function
# ============================================================

def scaling_function(x):
    """
    F(x) =
      - 2 sqrt(x)/sqrt(pi) exp(-2x) [sqrt(2) - 2 exp(x)]
      + (2 + 4x) Erf(sqrt(x))
      - (1 + 4x) Erf(sqrt(2x))
    """

    x = torch.as_tensor(
        x,
        dtype=torch.float64,
    )

    term1 = (
        -2.0
        * torch.sqrt(x)
        / math.sqrt(math.pi)
        * torch.exp(-2.0 * x)
        * (
            math.sqrt(2.0)
            - 2.0 * torch.exp(x)
        )
    )

    term2 = (
        (2.0 + 4.0 * x)
        * torch.erf(torch.sqrt(x))
    )

    term3 = (
        -(1.0 + 4.0 * x)
        * torch.erf(
            torch.sqrt(2.0 * x)
        )
    )

    return term1 + term2 + term3


# ============================================================
# Settings
# ============================================================

# vertical metric factor A_RFM: computed from the data (below,
# after the loaders), never set by hand. Same converged runs,
# alpha windows and eps_g^infinity as panel (a) (figureA.py):
# with p = 1 and alpha_c = 1,
#
#     1 / eps_g^infinity = |1 - alpha| / A,
#
# least squares through the origin, so A = 1 / slope.
A_DATA_DIRS = ["DATA/DATA_STABLE/"]   # figureA.py: DATA_DIRS
A_ALPHA_BELOW_MIN = 0.95      # figureA.py: alpha_below_min
A_ALPHA_BELOW_MAX = 0.981     # figureA.py: alpha_below_max
A_ALPHA_ABOVE_MIN = 1.016     # figureA.py: alpha_above_min
A_ALPHA_ABOVE_MAX = 1.046     # figureA.py: alpha_above_max
STABLE_WINDOW = 20000.0       # figureA.py: run_eg_inf
EG_INF_WINDOWS = 2            # figureA.py: run_eg_inf

# time metric factor S_TIME: not a free parameter, fixed by A_RFM
# and the alpha = 1 data (computed below, after the loaders).
#
# For small x, F(x) = C sqrt(x) with C = 4 (2 - sqrt 2) / sqrt(pi),
# so delta -> 0 in  delta eps_g / A = F(s kappa delta^2 gamma t / 4)
# gives at alpha = 1
#
#     eps_g(t) = A C sqrt(s kappa gamma / 4) sqrt(t)
#              = B_{alpha=1} sqrt(t)
#
#     =>  s = (1 / (kappa gamma)) (2 B_{alpha=1} / (A C))^2
#
# B_{alpha=1}: least-squares fit eps_g = B sqrt(t) to the mean of
# the alpha = 1 runs over B_FIT_T. 20 runs to T = 1e6: eps_g/sqrt(t)
# is flat for t >= 1e4 (B = 0.359 +- 0.013 (68%), independent of the
# window); for t < 1e4 it still decays from an early transient
ALPHA1_DIR = "DATA/CRITICAL/data_rfm_alpha1_T1e6/"
B_FIT_T = (1.0e4, 1.0e6)

C_SMALL_X = 4.0 * (2.0 - math.sqrt(2.0)) / math.sqrt(math.pi)

P_COLLAPSE = 1.0
Q_COLLAPSE = 2.0

N_ERRORBARS = 25
FONT_SIZE = 15

plt.rcParams.update({
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
})


# ============================================================
# Load data
# ============================================================

def load_statistics(data_dir):

    files = glob.glob(
        os.path.join(
            data_dir,
            "statistics_*.pt",
        )
    )

    data_list = [
        torch.load(
            f,
            map_location="cpu",
            weights_only=True,
        )
        for f in files
    ]

    return sorted(
        data_list,
        key=lambda data: float(data["alpha"]),
    )


# kappa = mu_1^2 + mu_*^2 = E[tanh(G)^2] - E[tanh(G)]^2, G ~ N(0, 1):
# a constant of the activation. The runs store a Monte Carlo estimate
# (RFM._estimate_activation_moments, 2e5 samples per run, ~0.2% run to
# run scatter); here it is computed exactly (Gauss-Hermite quadrature,
# 200 nodes) and used everywhere instead.
def exact_kappa(activation=np.tanh, n_nodes=200):

    nodes, weights = hermegauss(n_nodes)
    weights = weights / math.sqrt(2.0 * math.pi)

    sigma = activation(nodes)

    mu0 = np.sum(weights * sigma)

    return float(np.sum(weights * sigma**2) - mu0**2)


KAPPA = exact_kappa()


def get_kappa(data):
    """kappa of a run / statistics file: the exact constant KAPPA"""

    return KAPPA


# ------------------------------------------------------------
# S_TIME from A_RFM and the alpha = 1 amplitude b
# ------------------------------------------------------------

def alpha1_amplitude(data_dir, t_range):

    runs = [
        torch.load(
            f,
            map_location="cpu",
            weights_only=True,
        )
        for f in sorted(
            glob.glob(
                os.path.join(
                    data_dir,
                    "run_*.pt",
                )
            )
        )
    ]

    t = torch.as_tensor(runs[0]["time"], dtype=torch.float64)

    eg = torch.stack(
        [
            torch.as_tensor(run["eg"], dtype=torch.float64).flatten()
            for run in runs
        ]
    ).mean(dim=0)

    keep = (t >= t_range[0]) & (t <= t_range[1])

    sqrt_t = torch.sqrt(t[keep])

    b = (
        torch.sum(eg[keep] * sqrt_t)
        / torch.sum(sqrt_t**2)
    ).item()

    kappa = sum(get_kappa(run) for run in runs) / len(runs)
    gamma = float(runs[0]["gamma"])

    return b, kappa, gamma


B_ALPHA1, KAPPA_ALPHA1, GAMMA_ALPHA1 = alpha1_amplitude(
    ALPHA1_DIR,
    B_FIT_T,
)


# ------------------------------------------------------------
# eps_g^inf of one run, as figureA.py run_eg_inf: mean of eg over
# its last EG_INF_WINDOWS stability windows; of an alpha: mean
# over its runs
# ------------------------------------------------------------

def run_eg_inf(run):

    eg = torch.as_tensor(run["eg"], dtype=torch.float64).flatten()
    t = torch.as_tensor(run["time"], dtype=torch.float64).flatten()

    n = int(round(EG_INF_WINDOWS * STABLE_WINDOW / (t[1] - t[0]).item()))

    return eg[-n:].mean().item()


def runs_eg_inf(alpha):

    return torch.tensor(
        [
            run_eg_inf(
                torch.load(f, map_location="cpu", weights_only=True)
            )
            for data_dir in A_DATA_DIRS
            for f in sorted(
                glob.glob(
                    os.path.join(data_dir, f"run_*alpha{alpha:.4f}_*.pt")
                )
            )
        ],
        dtype=torch.float64,
    )


# ------------------------------------------------------------
# A_RFM from the plateaus (see the settings at the top)
# ------------------------------------------------------------

def plateau_amplitude(branch=None):
    """
    branch None: both branches together (A_RFM); "-" / "+": only
    alpha < 1 / alpha > 1 (A_MINUS / A_PLUS).
    """

    delta = []
    z = []

    for data_dir in A_DATA_DIRS:

        for data in load_statistics(data_dir):

            alpha = float(data["alpha"])

            # strict inequalities, as in figureA.load_stable_data
            below = A_ALPHA_BELOW_MIN < alpha < A_ALPHA_BELOW_MAX
            above = A_ALPHA_ABOVE_MIN < alpha < A_ALPHA_ABOVE_MAX

            if not {
                None: below or above,
                "-": below,
                "+": above,
            }[branch]:
                continue

            delta.append(abs(1.0 - alpha))
            z.append(1.0 / runs_eg_inf(alpha).mean().item())

    delta = torch.tensor(delta, dtype=torch.float64)
    z = torch.tensor(z, dtype=torch.float64)

    slope = (torch.sum(z * delta) / torch.sum(delta**2)).item()

    return 1.0 / slope, slope, len(delta)


A_RFM, A_SLOPE, A_N_ALPHA = plateau_amplitude()

print(
    f"A_RFM = 1/slope = {A_RFM:.4f} "
    f"(slope {A_SLOPE:.4f}, {A_N_ALPHA} alphas)"
)

S_TIME = (
    4.0
    * B_ALPHA1**2
    / (
        C_SMALL_X**2
        * A_RFM**2
        * KAPPA_ALPHA1
        * GAMMA_ALPHA1
    )
)

print(
    f"S_TIME = 4 b^2 / (C^2 A^2 kappa gamma) = {S_TIME:.4f} "
    f"(b = {B_ALPHA1:.4f}, A = {A_RFM}, kappa = {KAPPA_ALPHA1:.4f})"
)

# per branch (figure_2x2 (c) uses A_MINUS, (d) uses A_PLUS):
# slopes of panel (a) with p = 1, alpha_c = 1, each branch on its
# own; s follows from the same formula with A_pm
A_MINUS, _, _ = plateau_amplitude("-")
A_PLUS, _, _ = plateau_amplitude("+")

S_MINUS, S_PLUS = (
    4.0
    * B_ALPHA1**2
    / (C_SMALL_X**2 * A**2 * KAPPA_ALPHA1 * GAMMA_ALPHA1)
    for A in (A_MINUS, A_PLUS)
)

print(
    f"A_- = {A_MINUS:.4f}, s_- = {S_MINUS:.4f} | "
    f"A_+ = {A_PLUS:.4f}, s_+ = {S_PLUS:.4f}"
)


# ------------------------------------------------------------
# Bootstrap of A_-, A_+, B_{alpha=1}, kappa and s_-, s_+
#
# Starting from the independent runs: in every resample the runs of
# EACH alpha (the 12 alphas of panel (a) and alpha = 1) are drawn
# with replacement, the mean curves are rebuilt exactly as in the
# statistics files (shorter runs padded with their last value up to
# the longest drawn run), and the same procedures as for the central
# values give
#
#   eps_g^inf(alpha) = mean of the last 20% of the mean curve
#   A_pm             = 1 / |slope| of the through-origin fit of
#                      1/eps_g^inf vs alpha - 1 on each branch
#   B_{alpha=1}      = fit eps_g = B sqrt(t) of the alpha = 1 mean
#                      curve over B_FIT_T
#
# kappa is the exact constant KAPPA (no error). s_- and s_+ of one
# resample share its B. 68% interval
# (16%, 50%, 84%) over N_BOOT_S resamples; compared with first-order
# error propagation in the printout.
# ------------------------------------------------------------

N_BOOT_S = 5000
BOOT_SEED_S = 12345


def _branch_alphas(branch):

    alphas = []

    for data in load_statistics(A_DATA_DIRS[0]):

        alpha = round(float(data["alpha"]), 4)

        below = A_ALPHA_BELOW_MIN < alpha < A_ALPHA_BELOW_MAX
        above = A_ALPHA_ABOVE_MIN < alpha < A_ALPHA_ABOVE_MAX

        if (below if branch == "-" else above):
            alphas.append(alpha)

    return sorted(alphas)


def _tail_mean_sampler(alpha):
    """
    eps_g^inf of the runs of one alpha (run_eg_inf); returns a
    function giving, for drawn run indices (n_boot x n_runs), the
    mean over the drawn runs.
    """

    values = runs_eg_inf(alpha)

    def eg_inf(idx):

        return values[idx].mean(dim=1)

    return eg_inf, len(values)


def bootstrap_s(n_boot=N_BOOT_S, seed=BOOT_SEED_S, identity=False):
    """
    Resamples of (A_-, A_+, B, s_-, s_+). identity=True uses
    every run once (no resampling) and must reproduce the central
    values.
    """

    generator = torch.Generator().manual_seed(seed)

    def draw(n_runs):
        if identity:
            return torch.arange(n_runs)[None, :]
        return torch.randint(n_runs, (n_boot, n_runs), generator=generator)

    A = {}

    for branch in ("-", "+"):

        alphas = _branch_alphas(branch)
        x = torch.tensor([a - 1.0 for a in alphas], dtype=torch.float64)

        eg = []
        for alpha in alphas:
            sampler, n_runs = _tail_mean_sampler(alpha)
            eg.append(sampler(draw(n_runs)))

        z = 1.0 / torch.stack(eg, dim=1)
        A[branch] = 1.0 / ((z * x).sum(dim=1) / torch.sum(x**2)).abs()

    # alpha = 1: per-run sqrt(t) fits and kappas (same time grid, so
    # the fit of the mean curve is the mean of the per-run fits)
    b_runs = []

    for f in sorted(glob.glob(os.path.join(ALPHA1_DIR, "run_*.pt"))):

        run = torch.load(f, map_location="cpu", weights_only=True)

        t = torch.as_tensor(run["time"], dtype=torch.float64)
        eg = torch.as_tensor(run["eg"], dtype=torch.float64).flatten()

        keep = (t >= B_FIT_T[0]) & (t <= B_FIT_T[1])
        sqrt_t = torch.sqrt(t[keep])

        b_runs.append(
            (torch.sum(eg[keep] * sqrt_t) / torch.sum(sqrt_t**2)).item()
        )

    b_runs = torch.tensor(b_runs, dtype=torch.float64)

    idx = draw(len(b_runs))
    B = b_runs[idx].mean(dim=1)

    s = {
        branch: (
            4.0 * B**2
            / (C_SMALL_X**2 * A[branch]**2 * KAPPA_ALPHA1 * GAMMA_ALPHA1)
        )
        for branch in ("-", "+")
    }

    return {
        "A-": A["-"], "A+": A["+"], "B": B,
        "s-": s["-"], "s+": s["+"],
    }


# no resampling must give the central values
_central = bootstrap_s(identity=True)

for _key, _value in [
    ("A-", A_MINUS), ("A+", A_PLUS), ("B", B_ALPHA1),
    ("s-", S_MINUS), ("s+", S_PLUS),
]:
    assert abs(_central[_key].item() / _value - 1.0) < 1e-6, (
        _key, _central[_key].item(), _value,
    )

S_BOOT = bootstrap_s()

_QUANTILES = torch.tensor([0.16, 0.50, 0.84], dtype=torch.float64)

# {name: (16%, 50%, 84%)}
S_BOOT_Q = {
    key: torch.quantile(values, _QUANTILES).tolist()
    for key, values in S_BOOT.items()
}


def boot_err(key):
    """(err_plus, err_minus) of S_BOOT[key]: 84% - 50% and 50% - 16%"""
    lo, med, hi = S_BOOT_Q[key]
    return hi - med, med - lo


# B_{alpha=1} error used by figure_2x2 (b): the same resamples
B_ALPHA1_ERR_PLUS, B_ALPHA1_ERR_MINUS = boot_err("B")


def _rel_sigma(key):
    """half of the 68% interval, relative to the median"""
    lo, med, hi = S_BOOT_Q[key]
    return 0.5 * (hi - lo) / med


print(f"\nbootstrap over runs ({N_BOOT_S} resamples), 16/50/84%:")

for key in ("A-", "A+", "B", "s-", "s+"):
    lo, med, hi = S_BOOT_Q[key]
    print(
        f"  {key:6s} median {med:.4f}  +{hi - med:.4f} -{med - lo:.4f}"
        f"  ({100 * _rel_sigma(key):.2f}%)"
    )

# first-order propagation: ln s = 2 ln B - 2 ln A + const (kappa,
# gamma, c exact; A and B from different, independent runs)
for branch in ("-", "+"):

    r_a = _rel_sigma("A" + branch)
    r_b = _rel_sigma("B")

    rel = 2.0 * math.sqrt(r_b**2 + r_a**2)

    print(
        f"  s{branch}: first order {100 * rel:.2f}%  "
        f"(B {200 * r_b:.2f}%, A {200 * r_a:.2f}%)  vs bootstrap "
        f"{100 * _rel_sigma('s' + branch):.2f}%"
    )


# ============================================================
# Collapse variables
#
# Hypothesis:
#
#   delta * epsilon_g / A
#       =
#   F( s * kappa * delta^2 * gamma * t / 4 )
#
# ============================================================

def collapse_variables(
    data,
    A=A_RFM,
    s=S_TIME,
    p=P_COLLAPSE,
    q=Q_COLLAPSE,
):

    alpha = float(data["alpha"])
    delta = abs(1.0 - alpha)

    t = torch.as_tensor(
        data["time"],
        dtype=torch.float64,
    )

    eg = torch.as_tensor(
        data["eg_mean"],
        dtype=torch.float64,
    )

    eg_std = torch.as_tensor(
        data["eg_std"],
        dtype=torch.float64,
    )

    num_runs = int(data["num_runs"])

    eg_sem = (
        eg_std
        / math.sqrt(num_runs)
    )

    gamma = float(data["gamma"])
    kappa = get_kappa(data)

    # --------------------------------------------------------
    # Horizontal scaling variable
    # x = s * kappa * delta^2 * gamma * t / 4
    # --------------------------------------------------------

    x = (
        s
        * kappa
        * delta**q
        * gamma
        * t
        / 4.0
    )

    # --------------------------------------------------------
    # Vertical scaling variable
    # y = delta * epsilon_g / A
    # --------------------------------------------------------

    y = (
        delta**p
        * eg
        / A
    )

    yerr = (
        delta**p
        * eg_sem
        / A
    )

    return x, y, yerr


# markers of the collapse curves in figure_2x2 (c), (d)
MARKERS = [
    "o",
    "s",
    "^",
    "D",
    "v",
    "<",
    ">",
    "P",
    "X",
    "*",
]

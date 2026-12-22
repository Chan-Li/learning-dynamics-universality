"""Plot Fig. 3 from data/ (run from this directory)."""
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple


# ============================================================
# Easy-to-edit settings
# ============================================================

# internal_label: used by code, e.g. to match DMFT_CASE_LABEL
# display_label: shown in the legend
# folder: saved data folder
# kappa_time_factor: time-rescaling factor
CASE_SPECS = [
    (
        "Base",
        "Base",
        "data/base",
        1.0,
    ),
    (
        "Case 1",
        r"$d = 1.5d_0,\; N = 1.5N_0,\; n = 1.5n_0$",
        "data/case1",
        1.0,
    ),
    (
        "Case 2",
        r"$\tau = 1.0,\; F_{\star} = 0$",
        "data/case2",
        1.0,
    ),
    (
        "Case 3",
        r"$\kappa = 2\kappa_0,\; \lambda = 2\lambda_0$",
        "data/case3",
        2.0,
    ),
    (
        "Case 4",
        r"GCM",
        "data/case4",
        1.0,
    ),
    (
        "Case 5",
        r"$\gamma = \frac{1}{2}\gamma_0$",
        "data/case5",
        1.0,
    ),
]

# Seeds used for each case: exactly 20 independent runs per case.
# rng(r) = np.random.default_rng(r).choice(np.arange(1000), size, replace=False)
SEEDS_RNG21_20 = [615, 459, 240, 699, 295, 88, 767, 111, 339, 916,
                  624, 675, 379, 698, 941, 290, 972, 420, 596, 956]   # rng(21), size 20
SEEDS_RNG0_10 = [842, 813, 631, 507, 268, 40, 16, 306, 175, 75]       # rng(0), size 10
SEEDS_RNG21_10 = [463, 88, 602, 630, 298, 706, 383, 774, 293, 343]    # rng(21), size 10
CASE_SEEDS = {
    "data/base": SEEDS_RNG21_20,
    "data/case1": SEEDS_RNG0_10 + SEEDS_RNG21_10,
    "data/case2": SEEDS_RNG0_10 + SEEDS_RNG21_10,
    "data/case3": SEEDS_RNG0_10 + SEEDS_RNG21_10,
    "data/case4": SEEDS_RNG0_10 + SEEDS_RNG21_10,
    "data/case5": SEEDS_RNG21_20,
}

ERRORBAR = "std"          # "std" or "sem"
PLOT_EVERY = 5             # plot one point every this many epochs
SAVE_PATH = "fig3.pdf"

# Optional DMFT curve. Set DMFT_CASE_LABEL = None if you do not want it.
# This should match an internal_label in CASE_SPECS.
DMFT_CASE_LABEL = "Case 3"
DMFT_TEST_PATH = "data/DMFT/test_error.npy"
DMFT_TRAIN_PATH = "data/DMFT/train_error.npy"
DMFT_LINEWIDTH = 3.5


# ============================================================
# Basic utilities
# ============================================================

def estimate_activation_moments(activation=np.tanh, num_samples=500_000, seed=123):
    rng = np.random.default_rng(seed)
    G = rng.normal(size=num_samples)
    sigma_G = activation(G)

    mu0 = np.mean(sigma_G)
    mu1 = np.mean(G * sigma_G)
    mustar_sq = np.mean(sigma_G**2) - mu0**2 - mu1**2
    return mu0, mu1, mustar_sq


def mean_and_error(arrays, errorbar="std"):
    """arrays has shape (num_seeds, num_epochs)."""
    mean = arrays.mean(axis=0)
    std = arrays.std(axis=0)

    if errorbar == "std":
        err = std
    elif errorbar == "sem":
        err = std / np.sqrt(arrays.shape[0])
    else:
        raise ValueError("errorbar must be 'std' or 'sem'.")

    return mean, err


# ============================================================
# Load one case
# ============================================================

def load_case(
    case_dir,
    internal_label,
    display_label,
    base_mu1,
    base_mustar_sq,
    kappa_time_factor=1.0,
):
    files = []
    for seed in CASE_SEEDS[case_dir]:
        matches = glob.glob(os.path.join(case_dir, f"RFM_*_seed{seed}.npz"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one run for seed {seed} in {case_dir}, found {len(matches)}")
        files.append(matches[0])

    first = np.load(files[0], allow_pickle=True)

    d = int(first["d"])
    N = int(first["N"])
    n = int(first["n"])
    lr = float(first["lr"])
    gamma = float(first["gamma"])
    F1_sq = float(first["F1_sq"])
    tau_sq = float(first["tau_sq"])
    Fstar_sq = float(first["Fstar_sq"])

    psi1 = N / d
    psi2 = n / d
    alpha = psi1 / psi2
    s2 = F1_sq + tau_sq + Fstar_sq

    kappa_base = base_mu1**2 + base_mustar_sq
    kappa_time = kappa_time_factor * kappa_base
    eps0 = psi1 * base_mu1**2 * F1_sq / kappa_base

    test_all = []
    train_all = []
    for path in files:
        data = np.load(path, allow_pickle=True)
        test_all.append(np.asarray(data["test_error"], dtype=float))
        train_all.append(np.asarray(data["train_error"], dtype=float))

    test_all = np.asarray(test_all)
    train_all = np.asarray(train_all)

    test_mean, test_err = mean_and_error(test_all, ERRORBAR)
    train_mean, train_err = mean_and_error(train_all, ERRORBAR)

    epoch = np.arange(len(test_mean))
    t = lr * epoch
    t_star = gamma * kappa_time * t / alpha

    return {
        "internal_label": internal_label,
        "display_label": display_label,
        "epoch": epoch,
        "t": t,
        "t_star": t_star,

        "test_raw": test_mean,
        "train_raw": train_mean,
        "test_raw_err": test_err,
        "train_raw_err": train_err,

        "test_scaled": (test_mean - s2) / eps0,
        "train_scaled": train_mean / eps0,
        "test_scaled_err": test_err / eps0,
        "train_scaled_err": train_err / eps0,

        "num_seeds": len(files),
        "d": d,
        "N": N,
        "n": n,
        "psi1": psi1,
        "psi2": psi2,
        "alpha": alpha,
        "eps0": eps0,
        "kappa_time": kappa_time,
    }


# ============================================================
# Plot helpers
# ============================================================

def plot_errorbars(ax, x, y, yerr, color, filled):
    facecolor = color if filled else "none"
    ax.errorbar(
        x,
        y,
        yerr=yerr,
        fmt="o",
        markersize=6,
        capsize=2,
        linestyle="none",
        color=color,
        markeredgecolor=color,
        markerfacecolor=facecolor,
        alpha=0.85,
    )


def add_dmft_curve(ax, case, idx):
    """Add thick black DMFT curves to the right panel only."""
    if DMFT_CASE_LABEL is None or case["internal_label"] != DMFT_CASE_LABEL:
        return []

    if not (os.path.exists(DMFT_TEST_PATH) and os.path.exists(DMFT_TRAIN_PATH)):
        print("Skip DMFT curve: DMFT files not found.")
        return []

    dmft_test = np.average(np.load(DMFT_TEST_PATH), axis=0)
    dmft_train = np.average(np.load(DMFT_TRAIN_PATH), axis=0)

    ax.plot(
        case["t_star"][idx],
        dmft_test[idx],
        color="black",
        linestyle="--",
        linewidth=DMFT_LINEWIDTH,
        alpha=0.95,
    )
    ax.plot(
        case["t_star"][idx],
        dmft_train[idx],
        color="black",
        linestyle="-",
        linewidth=DMFT_LINEWIDTH,
        alpha=0.95,
    )

    return [
        Line2D([0], [0], color="black", linestyle="--", linewidth=DMFT_LINEWIDTH),
        Line2D([0], [0], color="black", linestyle="-", linewidth=DMFT_LINEWIDTH),
    ]


def make_case_legend_entry(color):
    test_handle = Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markerfacecolor="none",
        markeredgecolor=color,
        color=color,
        markersize=6,
    )
    train_handle = Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markerfacecolor=color,
        markeredgecolor=color,
        color=color,
        markersize=6,
    )
    return (test_handle, train_handle)


def plot_cases(cases, save_path=None):
    fig, (ax_raw, ax_scaled) = plt.subplots(1, 2, figsize=(14, 6))

    colors = plt.get_cmap("tab10").colors

    case_handles = []
    case_labels = []
    dmft_handles = []

    for i, case in enumerate(cases):
        color = colors[i % len(colors)]
        idx = np.arange(0, len(case["epoch"]), PLOT_EVERY)

        # Left panel: raw error
        plot_errorbars(
            ax_raw,
            case["t"][idx],
            case["test_raw"][idx],
            case["test_raw_err"][idx],
            color,
            filled=False,
        )
        plot_errorbars(
            ax_raw,
            case["t"][idx],
            case["train_raw"][idx],
            case["train_raw_err"][idx],
            color,
            filled=True,
        )

        # Right panel: rescaled error
        plot_errorbars(
            ax_scaled,
            case["t_star"][idx],
            case["test_scaled"][idx],
            case["test_scaled_err"][idx],
            color,
            filled=False,
        )
        plot_errorbars(
            ax_scaled,
            case["t_star"][idx],
            case["train_scaled"][idx],
            case["train_scaled_err"][idx],
            color,
            filled=True,
        )

        new_dmft_handles = add_dmft_curve(ax_scaled, case, idx)
        if new_dmft_handles:
            dmft_handles = new_dmft_handles

        case_handles.append(make_case_legend_entry(color))
        case_labels.append(case["display_label"])

    ax_raw.set_xlabel(r"$t$", fontsize=22)
    ax_raw.set_xlim(0, 20)
    ax_raw.set_ylabel("Raw error",fontsize=20)
    ax_raw.set_title("Raw RFM errors", fontsize=20)

    ax_scaled.set_xlabel(r"$t^*=\frac{\gamma\kappa}{\alpha}t$",fontsize=22)
    ax_scaled.set_ylabel("Reduced error",fontsize=20)
    ax_scaled.set_title("Corresponding-state rescaling", fontsize=20)
    for ax in [ax_raw, ax_scaled]:
        ax.tick_params(axis="both", labelsize=20)

    # Left legend: one row per case, with open markers and filled markers.
    ax_raw.legend(
        case_handles,
        case_labels,
        handler_map={tuple: HandlerTuple(ndivide=None)},
        title="open markers = generalization\nfilled markers = training",
        fontsize=15,
        title_fontsize=15,
        frameon=False,
        loc="best",
    )

    # Right legend: same case legend, plus thick black DMFT theory curves.
    right_handles = list(case_handles)
    right_labels = list(case_labels)
    if dmft_handles:
        right_handles += dmft_handles
        right_labels += ["DMFT generalization", "DMFT training"]

    ax_scaled.legend(
        right_handles,
        right_labels,
        handler_map={tuple: HandlerTuple(ndivide=None)},
        title="open markers = generalization\nfilled markers = training",
        fontsize=15,
        title_fontsize=15,
        frameon=False,
        loc="best",
    )

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    _, base_mu1, base_mustar_sq = estimate_activation_moments()

    print("Base activation moments:")
    print("mu1 =", base_mu1)
    print("mustar_sq =", base_mustar_sq)
    print("kappa_base =", base_mu1**2 + base_mustar_sq)

    cases = []
    for internal_label, display_label, case_dir, kappa_time_factor in CASE_SPECS:
        if not os.path.exists(case_dir):
            print(f"Skip {internal_label}: folder does not exist: {case_dir}")
            continue

        case = load_case(
            case_dir=case_dir,
            internal_label=internal_label,
            display_label=display_label,
            base_mu1=base_mu1,
            base_mustar_sq=base_mustar_sq,
            kappa_time_factor=kappa_time_factor,
        )
        cases.append(case)

        print(
            f"{internal_label:6s} | seeds={case['num_seeds']} | "
            f"d={case['d']}, N={case['N']}, n={case['n']} | "
            f"psi1={case['psi1']:.4f}, psi2={case['psi2']:.4f}, "
            f"alpha={case['alpha']:.4f} | eps0={case['eps0']:.4f}"
        )

    if not cases:
        raise RuntimeError("No cases loaded. Please check folder paths.")

    plot_cases(cases, save_path=SAVE_PATH)


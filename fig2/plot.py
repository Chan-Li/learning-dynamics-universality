"""Plot Fig. 2 from data/ (run from this directory)."""
import os
import numpy as np
import matplotlib.pyplot as plt


def load_saved_results(d, N, n, data_dir="data"):
    stat_file = f"{data_dir}/seeds_d{d}_N{N}_n{n}.npz"
    stat = np.load(stat_file)

    seeds = stat["seeds"]

    print(f"\nLoaded d={d}, N={N}, n={n}")
    print("Seeds:", seeds)

    RFM_test = []
    DMFT_test = []

    RFM_train = []
    DMFT_train = []

    for seed in seeds:
        filename = f"{data_dir}/run_d{d}_N{N}_n{n}_seed{seed}.npz"
        data = np.load(filename)

        RFM_test.append(data["NN_test_curve"])
        DMFT_test.append(data["DMFT_test_curve"])

        RFM_train.append(data["NN_train_curve"])
        DMFT_train.append(data["DMFT_train_curve"])

    RFM_test = np.array(RFM_test)
    DMFT_test = np.array(DMFT_test)

    RFM_train = np.array(RFM_train)
    DMFT_train = np.array(DMFT_train)

    return {
        "seeds": seeds,

        "RFM_test_mean": RFM_test.mean(axis=0),
        "RFM_test_std": RFM_test.std(axis=0),

        "DMFT_test_mean": DMFT_test.mean(axis=0),
        "DMFT_test_std": DMFT_test.std(axis=0),

        "RFM_train_mean": RFM_train.mean(axis=0),
        "RFM_train_std": RFM_train.std(axis=0),

        "DMFT_train_mean": DMFT_train.mean(axis=0),
        "DMFT_train_std": DMFT_train.std(axis=0),
    }


if __name__ == "__main__":

    d = 2000

    param_list = [
        (1000, 1000),
        (3000, 1000),
        (1000, 3000),
    ]

    results = {}

    for N, n in param_list:
        results[(N, n)] = load_saved_results(d, N, n)

    first_N, first_n = param_list[0]
    epochs = np.arange(
        len(results[(first_N, first_n)]["RFM_test_mean"])
    )

    dt = 0.1  # = lr used in the simulations (DMFT dt = lr)
    t = epochs * dt

    stride = 8
    idx = np.arange(0, len(epochs), stride)

    # ==================================================
    # Fig. 2: one row, two columns
    # left: test error
    # right: training error
    # ==================================================

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    for N, n in param_list:

        label = rf"$\psi_1={N/d:.1f}, \psi_2={n/d:.1f}$"

        # --------------------------
        # Test error
        # --------------------------

        ax = axes[0]

        line = ax.errorbar(
            t[idx],
            results[(N, n)]["RFM_test_mean"][idx],
            yerr=results[(N, n)]["RFM_test_std"][idx],
            fmt="o",
            linestyle="none",
            markerfacecolor="none", 
            markersize=6,
            capsize=2,
            alpha=0.85,
            label=label + " RFM",
        )

        color = line[0].get_color()

        ax.plot(
            t,
            results[(N, n)]["DMFT_test_mean"],
            linestyle="--",
            linewidth=2,
            color=color,
            label=label + " DMFT",
        )

        # --------------------------
        # Training error
        # --------------------------

        ax = axes[1]

        ax.errorbar(
            t[idx],
            results[(N, n)]["RFM_train_mean"][idx],
            yerr=results[(N, n)]["RFM_train_std"][idx],
            fmt="v",
            linestyle="none",
            markersize=6,
            capsize=2,
            alpha=0.85,
            color=color,
            label=label + " RFM",
        )

        ax.plot(
            t,
            results[(N, n)]["DMFT_train_mean"],
            linestyle="-",
            linewidth=2,
            color=color,
            label=label + " DMFT",
        )

    axes[0].set_xlabel(r"$t$", fontsize=18)
    axes[0].set_ylim(1.8,4.0)
    axes[0].set_ylabel("Generalization error",fontsize=18)

    axes[1].set_xlabel(r"$t$", fontsize=18)
    axes[1].set_ylabel("Training error", fontsize=18)

    axes[0].legend(fontsize=13)
    axes[1].legend(fontsize=14.5)
    axes[0].tick_params(labelsize=18)
    axes[1].tick_params(labelsize=18)

    fig.tight_layout()

    plt.savefig(
        "fig2.pdf",
        bbox_inches="tight",
    )

    plt.show()

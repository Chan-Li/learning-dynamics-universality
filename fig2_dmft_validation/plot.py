"""Fig. 2: DMFT prediction and finite-size simulations.

    python plot.py        # reads data/, writes fig2.pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "fig2.pdf"

D, LR = 2000, 0.1
SIZES = [(1000, 1000), (3000, 1000), (1000, 3000)]          # (N, n)
STRIDE = 8                                                   # one symbol every STRIDE updates


def load(N, n):
    files = sorted((HERE / "data" / f"N{N}_n{n}").glob("seed*.npz"))
    runs = [np.load(f) for f in files]
    return {key: np.array([r[key] for r in runs])
            for key in ("test_error", "train_error", "dmft_test_error", "dmft_train_error")}


fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

for N, n in SIZES:
    data = load(N, n)
    print(f"N={N}, n={n}: {len(data['test_error'])} runs")
    label = rf"$\psi_1={N / D:.1f}, \psi_2={n / D:.1f}$"
    t = LR * np.arange(data["test_error"].shape[1])
    idx = np.arange(0, len(t), STRIDE)
    color = None
    for ax, key, marker, face, line in [(axes[0], "test_error", "o", "none", "--"),
                                        (axes[1], "train_error", "v", None, "-")]:
        symbols = ax.errorbar(t[idx], data[key].mean(axis=0)[idx], yerr=data[key].std(axis=0)[idx],
                              fmt=marker, linestyle="none", markerfacecolor=face, markersize=6, capsize=2,
                              alpha=0.85, color=color, label=label + " RFM")
        color = symbols[0].get_color()
        ax.plot(t, data["dmft_" + key].mean(axis=0), linestyle=line, linewidth=2, color=color,
                label=label + " DMFT")

for ax, ylabel, size in [(axes[0], "Generalization error", 13), (axes[1], "Training error", 14.5)]:
    ax.set_xlabel(r"$t$", fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    ax.tick_params(labelsize=18)
    ax.legend(fontsize=size)
axes[0].set_ylim(1.8, 4.0)

fig.tight_layout()
fig.savefig(OUTPUT, bbox_inches="tight")
print("wrote", OUTPUT)

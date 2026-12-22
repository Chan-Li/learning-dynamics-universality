"""Fig. 3: corresponding-state collapse.

    python plot.py        # reads data/, writes fig3.pdf
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rfm import activation_moments  # noqa: E402

OUTPUT = HERE / "fig3.pdf"
STRIDE = 5                                                   # one symbol every STRIDE updates

# folder in data/, legend label, kappa / kappa_0
MODELS = [
    ("base", "Base", 1.0),
    ("size", r"$d = 1.5d_0,\; N = 1.5N_0,\; n = 1.5n_0$", 1.0),
    ("teacher", r"$\tau = 1.0,\; F_{\star} = 0$", 1.0),
    ("kappa", r"$\kappa = 2\kappa_0,\; \lambda = 2\lambda_0$", 2.0),
    ("gcm", r"GCM", 1.0),
    ("gamma", r"$\gamma = \frac{1}{2}\gamma_0$", 1.0),
]

_, MU1, MUSTAR_SQ = activation_moments(np.tanh, np.random.default_rng(123), 500_000)
KAPPA_0 = MU1**2 + MUSTAR_SQ


def symbols(ax, x, y, yerr, color, filled):
    ax.errorbar(x, y, yerr=yerr, fmt="o", markersize=6, capsize=2, linestyle="none", color=color,
                markeredgecolor=color, markerfacecolor=color if filled else "none", alpha=0.85)


fig, (ax_raw, ax_scaled) = plt.subplots(1, 2, figsize=(14, 6))
handles, labels = [], []

for (name, label, kappa_ratio), color in zip(MODELS, plt.get_cmap("tab10").colors):
    runs = [np.load(f) for f in sorted((HERE / "data" / name).glob("seed*.npz"))]
    p = {k: float(runs[0][k]) for k in ("d", "N", "n", "gamma", "lr", "F1_sq", "tau_sq", "Fstar_sq")}
    print(f"{name}: {len(runs)} runs")

    # reduced variables: t* = gamma kappa t / alpha, errors in units of epsilon_0 = psi_1 bet F_1^2
    t = p["lr"] * np.arange(len(runs[0]["test_error"]))
    t_star = p["gamma"] * kappa_ratio * KAPPA_0 * t / (p["N"] / p["n"])
    epsilon_0 = p["N"] / p["d"] * MU1**2 * p["F1_sq"] / KAPPA_0
    sigma_y_sq = p["F1_sq"] + p["tau_sq"] + p["Fstar_sq"]

    idx = np.arange(0, len(t), STRIDE)
    for key, shift, filled in [("test_error", sigma_y_sq, False), ("train_error", 0.0, True)]:
        errors = np.array([r[key] for r in runs])
        mean, std = errors.mean(axis=0)[idx], errors.std(axis=0)[idx]
        symbols(ax_raw, t[idx], mean, std, color, filled)
        symbols(ax_scaled, t_star[idx], (mean - shift) / epsilon_0, std / epsilon_0, color, filled)

    if name == "kappa":                                      # the run of the DMFT curves
        dmft = np.load(HERE / "data" / "dmft.npz")
        for key, style in [("test_error", "--"), ("train_error", "-")]:
            ax_scaled.plot(t_star[idx], dmft[key].mean(axis=0)[idx], color="black", linestyle=style,
                           linewidth=3.5, alpha=0.95)

    handles.append(tuple(Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=face,
                                markeredgecolor=color, color=color, markersize=6) for face in ("none", color)))
    labels.append(label)

ax_raw.set_xlabel(r"$t$", fontsize=22)
ax_raw.set_xlim(0, 20)
ax_raw.set_ylabel("Raw error", fontsize=20)
ax_raw.set_title("Raw RFM errors", fontsize=20)
ax_scaled.set_xlabel(r"$t^*=\frac{\gamma\kappa}{\alpha}t$", fontsize=22)
ax_scaled.set_ylabel("Reduced error", fontsize=20)
ax_scaled.set_title("Corresponding-state rescaling", fontsize=20)

dmft_handles = [Line2D([0], [0], color="black", linestyle=style, linewidth=3.5) for style in ("--", "-")]
for ax, h, l in [(ax_raw, handles, labels),
                 (ax_scaled, handles + dmft_handles, labels + ["DMFT generalization", "DMFT training"])]:
    ax.tick_params(axis="both", labelsize=20)
    ax.legend(h, l, handler_map={tuple: HandlerTuple(ndivide=None)},
              title="open markers = generalization\nfilled markers = training",
              fontsize=15, title_fontsize=15, frameon=False, loc="best")

fig.tight_layout()
fig.savefig(OUTPUT, bbox_inches="tight")
print("wrote", OUTPUT)

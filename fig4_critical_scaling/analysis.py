"""Fits and bootstrap errors for Fig. 4. Notation as in the paper.

    python analysis.py        # prints all fitted values

p, alpha_c   eps_g(inf)^(-1/p) is fitted by a line in alpha on each side of alpha = 1. p_best is the
             exponent for which the two lines reach zero at the same alpha, alpha_c^fit.
D_-, D_+     1/eps_g(inf) = |alpha - 1| / D, one fit through the origin for each side.
B            eps_g(t) = B sqrt(t) at alpha = 1, for 1e4 <= t <= 1e6.
g_-, g_+     g = 4 (2 - sqrt 2)^2 D^2 gamma kappa / (pi B^2).
omega        eps_g(t) = c_0 + c_1 t^omega at alpha = 1, t >= 1e3; omega_best has the smallest residual.

Errors are 68% intervals from resampling the 20 independent runs at each alpha.
"""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from numpy.polynomial.hermite_e import hermegauss

DATA = Path(__file__).resolve().parent / "data"

# fitted; plotted in (a) but not fitted
FIT_BELOW = [0.955, 0.96, 0.965, 0.97, 0.975, 0.98]
FIT_ABOVE = [1.02, 1.025, 1.03, 1.035, 1.04, 1.045]
FAR_BELOW = [0.80, 0.85, 0.88, 0.90, 0.92, 0.93, 0.94]
FAR_ABOVE = [1.06, 1.07, 1.08, 1.10, 1.12, 1.15, 1.20]

GAMMA = 0.5
P_GRID = np.linspace(0.60, 1.40, 401)
OMEGA_GRID = np.linspace(0.40, 0.60, 201)
B_FIT_T = (1.0e4, 1.0e6)
OMEGA_FIT_T_MIN, OMEGA_FIT_POINTS = 1.0e3, 150
STATIONARY_TIME = 4.0e4                                      # eps_g(inf): mean over the last two windows
N_BOOT, N_BOOT_OMEGA, BOOT_SEED = 5000, 1000, 12345


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_runs(alpha):
    """Time grids and generalization errors of the runs at one alpha."""
    runs = [_load(f) for f in sorted((DATA / f"alpha_{alpha:.4f}").glob("run*.pt"))]
    if not runs:
        raise FileNotFoundError(f"no runs in {DATA}/alpha_{alpha:.4f}")
    return [(r["time"].double().numpy(), r["eg"].double().numpy()) for r in runs]


def load_statistics(alpha):
    """Time, mean and standard error of the generalization error at one alpha."""
    s = _load(DATA / f"alpha_{alpha:.4f}" / "statistics.pt")
    return s["time"].double().numpy(), s["eg_mean"].numpy(), s["eg_std"].numpy() / math.sqrt(s["num_runs"])


def stationary_errors(alpha):
    """eps_g(inf) of every run at one alpha."""
    return np.array([eg[-round(STATIONARY_TIME / (t[1] - t[0])):].mean() for t, eg in load_runs(alpha)])


def tanh_kappa(nodes=200):
    """kappa = Var[tanh(z)], z ~ N(0,1), by Gauss-Hermite quadrature."""
    z, w = hermegauss(nodes)
    w = w / math.sqrt(2.0 * math.pi)
    return float(np.sum(w * np.tanh(z) ** 2) - np.sum(w * np.tanh(z)) ** 2)


def scaling_function(u):
    """Universal scaling function F(u)."""
    erf = lambda x: torch.erf(torch.as_tensor(x, dtype=torch.float64)).numpy()  # noqa: E731
    u = np.asarray(u, dtype=float)
    return (-2.0 * np.sqrt(u) / math.sqrt(math.pi) * np.exp(-2.0 * u) * (math.sqrt(2.0) - 2.0 * np.exp(u))
            + (2.0 + 4.0 * u) * erf(np.sqrt(u)) - (1.0 + 4.0 * u) * erf(np.sqrt(2.0 * u)))


def line_fits(alphas, eg_inf, p):
    """Slope and intercept of eg_inf^(-1/p) versus alpha; eg_inf has shape (..., len(alphas))."""
    x = np.asarray(alphas)
    z = eg_inf ** (-1.0 / p)
    slope = np.sum(z * (x - x.mean()), axis=-1) / np.sum((x - x.mean()) ** 2)
    return slope, z.mean(axis=-1) - slope * x.mean()


def zero_crossings(alphas, eg_inf, p_values):
    """alpha where the fitted line vanishes, for every p; shape (..., len(p_values))."""
    fits = [line_fits(alphas, eg_inf, p) for p in p_values]
    return np.stack([-intercept / slope for slope, intercept in fits], axis=-1)


def common_crossing(eg_below, eg_above):
    """(p, alpha_c) where the lines of the two sides vanish at the same alpha; nan if they never do."""
    minus = np.atleast_2d(zero_crossings(FIT_BELOW, eg_below, P_GRID))
    plus = np.atleast_2d(zero_crossings(FIT_ABOVE, eg_above, P_GRID))
    diff = plus - minus
    change = np.sign(diff[:, :-1]) != np.sign(diff[:, 1:])
    i, rows = change.argmax(axis=1), np.arange(len(diff))
    w = diff[rows, i] / (diff[rows, i] - diff[rows, i + 1])
    p = P_GRID[i] + w * (P_GRID[i + 1] - P_GRID[i])
    alpha_c = 0.5 * ((1 - w) * (minus + plus)[rows, i] + w * (minus + plus)[rows, i + 1])
    found = change.any(axis=1)
    return np.where(found, p, np.nan), np.where(found, alpha_c, np.nan)


def slope_through_origin(alphas, eg_inf):
    """Slope of 1/eg_inf versus alpha - 1, for p = 1 and alpha_c = 1."""
    x = np.asarray(alphas) - 1.0
    return np.sum(x / eg_inf, axis=-1) / np.sum(x**2)


def omega_residuals(t, eg):
    """RMS relative residual of eg = c0 + c1 t^omega for every omega; eg has shape (..., len(t))."""
    w = 1.0 / eg                                             # weights: minimize the relative residual
    out = []
    for omega in OMEGA_GRID:
        a, b = w, w * t**omega                               # a c0 + b c1 = 1
        aa, ab, bb = np.sum(a * a, -1), np.sum(a * b, -1), np.sum(b * b, -1)
        sa, sb, det = np.sum(a, -1), np.sum(b, -1), aa * bb - ab**2
        c0, c1 = (bb * sa - ab * sb) / det, (aa * sb - ab * sa) / det
        out.append(np.sqrt(np.mean((1.0 - c0[..., None] * a - c1[..., None] * b) ** 2, axis=-1)))
    return np.stack(out, axis=-1)


def interval(samples):
    """16%, 50% and 84% quantiles."""
    return np.nanquantile(samples, [0.16, 0.50, 0.84])


def errors(samples):
    """(+, -) distances from the median to the ends of the 68% interval."""
    low, median, high = interval(samples)
    return high - median, median - low


def draw(generator, *size):
    return torch.randint(20, size, generator=generator).numpy()


def analyze():
    r = SimpleNamespace(kappa=tanh_kappa())
    fitted = FIT_BELOW + FIT_ABOVE
    runs = {a: stationary_errors(a) for a in fitted + FAR_BELOW + FAR_ABOVE}
    r.eg_inf = {a: v.mean() for a, v in runs.items()}
    below, above = (np.array([r.eg_inf[a] for a in side]) for side in (FIT_BELOW, FIT_ABOVE))

    # (a) p, alpha_c and the slopes
    generator = torch.Generator().manual_seed(BOOT_SEED)
    idx = np.stack([[draw(generator, 20) for _ in fitted] for _ in range(N_BOOT)])       # (N_BOOT, 12, 20)
    boot = np.stack([runs[a][idx[:, k]].mean(axis=1) for k, a in enumerate(fitted)], axis=1)
    boot_below, boot_above = boot[:, :6], boot[:, 6:]
    r.p_best = round(common_crossing(below, above)[0].item(), 2)
    r.p_boot, r.alpha_c_boot = common_crossing(boot_below, boot_above)
    r.fit_below, r.fit_above = line_fits(FIT_BELOW, below, r.p_best), line_fits(FIT_ABOVE, above, r.p_best)
    r.alpha_c_ends = [-b / m for m, b in (r.fit_below, r.fit_above)]
    r.slope = {"-": slope_through_origin(FIT_BELOW, below), "+": slope_through_origin(FIT_ABOVE, above)}
    r.slope_boot = {"-": slope_through_origin(FIT_BELOW, boot_below), "+": slope_through_origin(FIT_ABOVE, boot_above)}

    # (a) error bars of the points, and the inset
    r.z_err = {a: (boot[:, k] ** (-1.0 / r.p_best)).std(ddof=1) for k, a in enumerate(fitted)}
    generator = torch.Generator().manual_seed(BOOT_SEED + 1)
    for a in FAR_BELOW + FAR_ABOVE:
        r.z_err[a] = (runs[a][draw(generator, N_BOOT, 20)].mean(axis=1) ** (-1.0 / r.p_best)).std(ddof=1)
    k = np.arange(round((0.90 - r.p_best) / 0.01), round((1.10 - r.p_best) / 0.01) + 1)
    r.p_inset = r.p_best + 0.01 * k
    gap = lambda lo, hi: zero_crossings(FIT_ABOVE, hi, r.p_inset) - zero_crossings(FIT_BELOW, lo, r.p_inset)  # noqa: E731
    r.gap, r.gap_err = np.abs(gap(below, above)), gap(boot_below, boot_above).std(axis=0, ddof=1)

    # (b) alpha = 1: B and omega
    critical = load_runs(1.0)
    t, eg = critical[0][0], np.stack([e for _, e in critical])
    window = (t >= B_FIT_T[0]) & (t <= B_FIT_T[1])
    B_runs = np.sum(eg[:, window] * np.sqrt(t[window]), axis=1) / np.sum(t[window])
    r.B = B_runs.mean()
    keep = t >= 100.0
    r.t_critical, r.eg_critical = t[keep], eg[:, keep]
    log_times = torch.logspace(3, math.log10(t[-1]), OMEGA_FIT_POINTS, dtype=torch.float64).numpy()
    points = np.unique(np.clip(np.searchsorted(r.t_critical, log_times), 0, len(r.t_critical) - 1))
    t_fit, eg_fit = r.t_critical[points], r.eg_critical[:, points]
    generator = torch.Generator().manual_seed(BOOT_SEED)
    r.residual = omega_residuals(t_fit, eg_fit.mean(axis=0))
    r.residual_boot = omega_residuals(t_fit, eg_fit[np.stack([draw(generator, 20) for _ in range(N_BOOT_OMEGA)])].mean(axis=1))
    r.omega_best = OMEGA_GRID[r.residual.argmin()]
    r.omega_boot = OMEGA_GRID[r.residual_boot.argmin(axis=1)]

    # (c), (d) metric factors, with one joint bootstrap of D_-, D_+ and B
    generator = torch.Generator().manual_seed(BOOT_SEED)
    boot = {s: np.stack([runs[a][draw(generator, N_BOOT, 20)].mean(axis=1) for a in side], axis=1)
            for s, side in (("-", FIT_BELOW), ("+", FIT_ABOVE))}
    r.B_boot = B_runs[draw(generator, N_BOOT, 20)].mean(axis=1)
    g = lambda D, B: 4.0 * (2.0 - math.sqrt(2.0)) ** 2 * D**2 * GAMMA * r.kappa / (math.pi * B**2)  # noqa: E731
    r.D = {s: 1.0 / abs(r.slope[s]) for s in "-+"}
    r.D_boot = {s: 1.0 / np.abs(slope_through_origin(side, boot[s])) for s, side in (("-", FIT_BELOW), ("+", FIT_ABOVE))}
    r.g = {s: g(r.D[s], r.B) for s in "-+"}
    r.g_boot = {s: g(r.D_boot[s], r.B_boot) for s in "-+"}
    return r


def report(r):
    def line(name, value, samples, digits=3):
        plus, minus = errors(samples)
        print(f"{name:12s} {value:.{digits}f}  +{plus:.{digits}f} -{minus:.{digits}f}")

    line("alpha_c^fit", interval(r.alpha_c_boot)[1], r.alpha_c_boot, 4)
    line("p_best", r.p_best, r.p_boot, 2)
    line("omega_best", r.omega_best, r.omega_boot, 2)
    line("B", r.B, r.B_boot)
    for s in "-+":
        line(f"slope_{s}", r.slope[s], r.slope_boot[s])
    for s in "-+":
        line(f"D_{s}", r.D[s], r.D_boot[s])
    for s in "-+":
        line(f"g_{s}", r.g[s], r.g_boot[s])


if __name__ == "__main__":
    report(analyze())

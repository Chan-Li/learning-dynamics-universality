import os
import sys
import csv
import glob
import math
import re
import time
import argparse

import torch

# RFM.py lives one level up (FIGURE3/)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from RFM import RandomFeatureModel


# ============================================================
# Test-set generalization error for the Figure 3 runs
#
# Same model, parameters, SGD dynamics and strict stopping criterion
# as the DATA/DATA_STABLE runs (run_rfm_below.py), and the same seeds
# as the stored data. torch random streams depend on the device: the
# stored runs were made on CUDA, so only --device cuda gives the same
# realization as the stored run with that seed; on cpu / mps the runs
# are new, statistically equivalent realizations.
#
# At every saved time two generalization errors are recorded:
#
#   eg      : from the order parameters (as in DATA/)
#   eg_test : mean squared error on a fixed test set of NUM_TEST
#             fresh samples from the same teacher
#
# --stop-on selects which one the stopping criterion uses
# (default eg_test). The test set is drawn with its own generator
# (seed + TEST_SEED_OFFSET), so it does not consume model.rng and the
# training trajectory is the same as without it.
#
# After the last run of an alpha, the runs are aggregated into
# statistics_*.pt in the format of DATA/DATA_STABLE, with eg_mean /
# eg_std taken from the error used for stopping, so figureA.py and
# figureC.py can read them directly; the other error is stored as
# eg_formula_* or eg_test_*.
# ============================================================

DTYPE = torch.float32

D = 10_000
N_TRAIN = 5_000

GAMMA = 0.5
LR = 0.1
LAM = 0.0

F1_SQ = 1.0
TAU_SQ = 0.5
FSTAR_SQ = 0.5

INPUT_DISTRIBUTION = "gaussian"
THETA_DISTRIBUTION = "gaussian"

# strict stopping criterion of DATA/DATA_STABLE (see its README.md)
T_MAX = 2_500_000.0
T_MIN = 100_000.0
STABLE_WINDOW = 20_000.0
STABLE_TOL = 2e-4
STABLE_CONSECUTIVE = 2

# alpha = 1 (DATA/CRITICAL): fixed T, no stopping criterion
T_MAX_ALPHA1 = 1_000_000.0

SAVE_DT = 100.0

NUM_TEST = 10_000

# training seeds are < 1e6, so test seeds never coincide with one
TEST_SEED_OFFSET = 1_000_000

# alphas fitted in panel (a) (figureA.py), farthest from alpha_c
# first (cheapest), as in the original run scripts
ALPHAS_DEFAULT = [0.955, 1.045, 0.96, 1.04, 0.965, 1.035,
                  0.97, 1.03, 0.975, 1.025, 0.98, 1.02]

# seeds of the stored runs: MANIFEST.csv next to this script (on the
# server, where DATA/ is absent) or in DATA/DATA_STABLE
MANIFEST = next(
    p for p in [os.path.join(HERE, "MANIFEST.csv"),
                os.path.join(ROOT, "DATA", "DATA_STABLE", "MANIFEST.csv")]
    if os.path.exists(p)
)
ALPHA1_DIR = os.path.join(ROOT, "DATA", "CRITICAL", "data_rfm_alpha1_T1e6")

# seeds of the alpha = 1 runs (DATA/CRITICAL), for the server where
# DATA/ is absent: lines "run_index,seed"
ALPHA1_SEEDS = os.path.join(HERE, "alpha1_seeds.csv")

out_dir = os.path.join(HERE, "data")


# ============================================================
# Seeds of the stored Figure 3 runs
# ============================================================

def stored_runs(alpha):
    """[(run_index, seed)] of the stored runs at this alpha."""

    if abs(alpha - 1.0) < 1e-9:
        if os.path.exists(ALPHA1_SEEDS):
            with open(ALPHA1_SEEDS) as fh:
                return sorted(
                    (int(r["run_index"]), int(r["seed"]))
                    for r in csv.DictReader(fh)
                )
        runs = []
        for f in sorted(glob.glob(os.path.join(ALPHA1_DIR, "run_*.pt"))):
            m = re.search(r"_run(\d+)_seed(\d+)\.pt$", f)
            runs.append((int(m.group(1)), int(m.group(2))))
        return runs

    runs = []
    with open(MANIFEST) as fh:
        for row in csv.DictReader(fh):
            if abs(float(row["alpha"]) - alpha) < 1e-9:
                # file name index (run00-19); the index stored inside
                # merged files is 0-9 (DATA_STABLE/README.md)
                m = re.search(r"_run(\d+)_seed", row["file"])
                runs.append((int(m.group(1)), int(row["seed"])))
    if not runs:
        raise ValueError(f"no stored runs for alpha = {alpha}")
    return sorted(runs)


def new_runs(num_runs, master_seed):
    """
    [(run_index, seed)] of num_runs fresh seeds: drawn like the run
    scripts (randperm of 0..999999 with MASTER_SEED), skipping every
    seed of the stored runs (all alphas and alpha = 1).
    """

    used = set()
    with open(MANIFEST) as fh:
        used.update(int(r["seed"]) for r in csv.DictReader(fh))
    used.update(seed for _, seed in stored_runs(1.0))

    generator = torch.Generator(device="cpu")
    generator.manual_seed(master_seed)
    pool = torch.randperm(1_000_000, generator=generator).tolist()

    seeds = [s for s in pool if s not in used][:num_runs]
    return list(enumerate(seeds))


def labels(alpha, t_max, stop, stop_on, tag=""):
    N = int(round(alpha * N_TRAIN))
    if not stop:
        t_label = f"T{int(t_max)}"
    else:
        t_label = "Tstable_test" if stop_on == "eg_test" else "Tstable"
    # tag: e.g. "_newseeds40" for runs with fresh seeds
    return N, N / N_TRAIN, t_label + tag


def run_path(alpha, run_index, seed, t_max, stop, stop_on, tag=""):
    N, alpha_actual, t_label = labels(alpha, t_max, stop, stop_on, tag)
    return os.path.join(
        out_dir,
        f"run_d{D}_N{N}_n{N_TRAIN}_alpha{alpha_actual:.4f}_{t_label}"
        f"_run{run_index:02d}_seed{seed}.pt",
    )


# ============================================================
# One run
# ============================================================

@torch.no_grad()
def run_one(alpha, run_index, seed, device, num_test, t_max, stop, stop_on,
            tag=""):

    filename = run_path(alpha, run_index, seed, t_max, stop, stop_on, tag)
    N, alpha_actual, _ = labels(alpha, t_max, stop, stop_on, tag)

    if os.path.exists(filename):
        print(f"Already exists: {os.path.basename(filename)}")
        return filename

    epochs = int(round(t_max / LR))
    save_every = max(1, int(round(SAVE_DT / LR)))

    print("=" * 72)
    print(f"alpha = {alpha_actual:.4f} | N = {N} | run {run_index:02d} | "
          f"seed = {seed} | num_test = {num_test} | stop on {stop_on}")
    print(f"device = {device}"
          + (f" | GPU = {torch.cuda.get_device_name(device)}"
             if device.type == "cuda" else ""))
    print("=" * 72, flush=True)

    start_time = time.time()

    model = RandomFeatureModel(
        d=D, N=N, n=N_TRAIN, epochs=epochs,
        lam=LAM, gamma=GAMMA,
        F1_sq=F1_SQ, tau_sq=TAU_SQ, Fstar_sq=FSTAR_SQ,
        activation=torch.tanh, lr=LR,
        input_distribution=INPUT_DISTRIBUTION,
        theta_distribution=THETA_DISTRIBUTION,
        nonlinear_fn=None, seed=seed, device=device, dtype=DTYPE,
    )

    Phi = model.feature_matrix(model.X_train)
    y = model.y_train
    del model.X_train

    # --------------------------------------------------------
    # Test set: same teacher (beta, G_nl, tau), own generator
    # --------------------------------------------------------

    test_seed = seed + TEST_SEED_OFFSET
    train_rng = model.rng
    model.rng = torch.Generator(device=device)
    model.rng.manual_seed(test_seed)
    X_test, y_test = model.generate_data(num_test)
    model.rng = train_rng

    Phi_test = model.feature_matrix(X_test)
    del X_test

    # labels are made: G_nl is no longer needed
    model.G_nl = None
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Storage
    # --------------------------------------------------------

    n_save = epochs // save_every + 2
    keys = ["epoch", "time", "train_error", "eg", "eg_test", "C", "C_theta", "m"]
    store = {k: torch.empty(n_save, dtype=torch.float64) for k in keys}
    save_index = 0

    residual = Phi @ model.a / model.sqrt_N - y

    def measure(step):
        nonlocal save_index

        C = (torch.sum(model.a * model.a) / model.N).item()
        m = (model.a.T @ model.s / model.N).item()
        thetaTa = model.theta.T @ model.a
        C_theta = (torch.sum(thetaTa * thetaTa) / (model.d * model.N)).item()

        eg = (model.s2 + model.mustar_sq * C + model.mu1**2 * C_theta
              - 2.0 * math.sqrt(model.psi1) * m)

        eg_test = torch.mean(
            (y_test - Phi_test @ model.a / model.sqrt_N) ** 2
        ).item()

        train_error = torch.mean(residual**2).item()

        for k, v in zip(keys, [step, step * model.lr, train_error, eg,
                               eg_test, C, C_theta, m]):
            store[k][save_index] = v
        save_index += 1

    measure(0)

    window_saves = max(1, int(round(STABLE_WINDOW / (save_every * LR))))
    stable_count = 0
    stopped_stable = False
    rel_changes = []

    # --------------------------------------------------------
    # SGD dynamics (as in run_rfm_below.py)
    # --------------------------------------------------------

    for step in range(1, epochs + 1):

        mask = (
            torch.rand(model.n, 1, generator=model.rng,
                       device=device, dtype=DTYPE)
            < model.gamma
        ).to(DTYPE)

        grad_a = Phi.T @ (mask * residual) / model.sqrt_N + model.lam * model.a
        model.a -= model.lr * grad_a

        residual = Phi @ model.a / model.sqrt_N - y

        if step % save_every != 0 and step != epochs:
            continue

        measure(step)

        if save_index % 25 == 0 or step == epochs:
            print(f"t = {step * LR:9.1f} | eg = {store['eg'][save_index-1]:.6f}"
                  f" | eg_test = {store['eg_test'][save_index-1]:.6f}"
                  f" | train = {store['train_error'][save_index-1]:.6f}"
                  f" | {(time.time() - start_time) / 60:.1f} min", flush=True)

        if not stop:
            continue

        t_now = step * LR
        if (t_now >= T_MIN and save_index >= 2 * window_saves
                and (save_index - 1) % window_saves == 0):

            e = store[stop_on]
            eg_last = e[save_index - window_saves:save_index].mean().item()
            eg_prev = e[save_index - 2 * window_saves:
                        save_index - window_saves].mean().item()
            rel_change = abs(eg_last - eg_prev) / abs(eg_last)
            rel_changes.append(rel_change)

            stable_count = stable_count + 1 if rel_change < STABLE_TOL else 0
            print(f"stability check ({stop_on}) | t = {t_now:9.1f} | rel_change = "
                  f"{rel_change:.2e} | count = {stable_count}/{STABLE_CONSECUTIVE}",
                  flush=True)

            if stable_count >= STABLE_CONSECUTIVE:
                stopped_stable = True
                print(f"Stable at t = {t_now:.1f}, stopping.")
                break

    if stop and not stopped_stable:
        print(f"WARNING: not stable by T_MAX = {t_max:.0f}")

    output = {k: v[:save_index].clone() for k, v in store.items()}
    output["epoch"] = output["epoch"].to(torch.int64)
    output.update(
        d=D, N=N, n=N_TRAIN, alpha=alpha_actual, delta=alpha_actual - 1.0,
        psi1=N / D, psi2=N_TRAIN / D, gamma=GAMMA, lr=LR, lam=LAM,
        T_max=t_max, t_stop=float(output["time"][-1].item()),
        stopped_stable=stopped_stable, stable_tol=STABLE_TOL,
        stop_on=stop_on, rel_changes=torch.tensor(rel_changes, dtype=torch.float64),
        F1_sq=F1_SQ, tau_sq=TAU_SQ, Fstar_sq=FSTAR_SQ,
        mu0=model.mu0, mu1=model.mu1, mustar_sq=model.mustar_sq,
        kappa=model.kappa, num_test=num_test, test_seed=test_seed,
        run_index=run_index, seed=seed,
    )

    os.makedirs(out_dir, exist_ok=True)
    torch.save(output, filename)
    print(f"Saved {os.path.basename(filename)} "
          f"({(time.time() - start_time) / 60:.1f} min)", flush=True)
    return filename


# ============================================================
# Aggregate one alpha (format of DATA/DATA_STABLE/statistics_*.pt)
# ============================================================

def aggregate_alpha(alpha, t_max, stop, stop_on, runs=None, tag=""):

    if runs is None:
        runs = stored_runs(alpha)
    files = [run_path(alpha, r, s, t_max, stop, stop_on, tag) for r, s in runs]
    if not all(os.path.exists(f) for f in files):
        print(f"alpha = {alpha}: {sum(map(os.path.exists, files))}/{len(files)} "
              f"runs done, not aggregated yet")
        return

    N, alpha_actual, t_label = labels(alpha, t_max, stop, stop_on, tag)
    data = [torch.load(f, map_location="cpu", weights_only=True) for f in files]
    ref = max(data, key=lambda r: len(r["time"]))
    n_max = len(ref["time"])

    # runs that stopped earlier keep their last value (as run_rfm_below.py)
    def stack(key):
        return torch.stack([
            torch.cat([r[key], r[key][-1:].expand(n_max - len(r[key]))])
            for r in data
        ]).double()

    def mean_std(key):
        x = stack(key)
        return x.mean(0), x.std(0, correction=0)

    other = "eg_test" if stop_on == "eg" else "eg"
    other_name = "eg_test" if other == "eg_test" else "eg_formula"

    eg_mean, eg_std = mean_std(stop_on)
    other_mean, other_std = mean_std(other)
    train_mean, train_std = mean_std("train_error")
    kappa = torch.tensor([r["kappa"] for r in data], dtype=torch.float64)
    delta = alpha_actual - 1.0
    time_ = ref["time"].double()
    t_star = (N_TRAIN / D) * kappa.mean() * time_

    stats = dict(
        seeds=torch.tensor([r["seed"] for r in data]),
        run_indices=torch.tensor([r["run_index"] for r in data]),
        num_runs=len(data),
        epoch=ref["epoch"], time=time_, t_star=t_star,
        eg_mean=eg_mean, eg_std=eg_std,
        **{f"{other_name}_mean": other_mean, f"{other_name}_std": other_std},
        eg_source=stop_on,
        train_mean=train_mean, train_std=train_std,
        x_delta2_t=delta**2 * time_,
        x_delta2_gamma_t=delta**2 * GAMMA * time_,
        x_delta2_tstar=delta**2 * t_star,
        y_delta_eg_mean=abs(delta) * eg_mean, y_delta_eg_std=abs(delta) * eg_std,
        d=D, N=N, n=N_TRAIN, alpha=alpha_actual, delta=delta,
        psi1=N / D, psi2=N_TRAIN / D, gamma=GAMMA, lr=LR, lam=LAM, T_max=t_max,
        t_stop=torch.tensor([r["t_stop"] for r in data], dtype=torch.float64),
        all_stopped_stable=all(r["stopped_stable"] for r in data),
        stable_tol=STABLE_TOL, stop_on=stop_on, num_test=data[0]["num_test"],
        F1_sq=F1_SQ, tau_sq=TAU_SQ, Fstar_sq=FSTAR_SQ,
        mu1_mean=sum(r["mu1"] for r in data) / len(data),
        mustar_sq_mean=sum(r["mustar_sq"] for r in data) / len(data),
        kappa_mean=kappa.mean().item(), kappa_std=kappa.std(correction=0).item(),
    )

    path = os.path.join(
        out_dir,
        f"statistics_d{D}_N{N}_n{N_TRAIN}_alpha{alpha_actual:.4f}_{t_label}.pt",
    )
    torch.save(stats, path)
    print(f"Aggregated {len(data)} runs -> {os.path.basename(path)} "
          f"(all stopped stable: {stats['all_stopped_stable']})", flush=True)


# ============================================================
# Main
# ============================================================

def main():

    global out_dir

    parser = argparse.ArgumentParser(
        description="Re-run Figure 3 realizations with a test-set eps_g."
    )
    parser.add_argument("--alpha", type=float, nargs="+", default=ALPHAS_DEFAULT,
                        help="default: the 12 alphas fitted in panel (a)")
    parser.add_argument("--runs", type=int, nargs="*", default=None,
                        help="run indices (default: all stored runs of each alpha)")
    parser.add_argument("--device", default=None,
                        help="cuda, mps or cpu (default: cuda if available, else cpu)")
    parser.add_argument("--num-test", type=int, default=NUM_TEST)
    parser.add_argument("--stop-on", choices=["eg_test", "eg"], default="eg_test",
                        help="error used by the stopping criterion")
    parser.add_argument("--t-max", type=float, default=None,
                        help="override the time cap (default: 2.5e6, or 1e6 at alpha = 1)")
    parser.add_argument("--out-dir", default=out_dir)
    args = parser.parse_args()

    out_dir = args.out_dir

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device {device}", flush=True)

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    for alpha in args.alpha:
        is_alpha1 = abs(alpha - 1.0) < 1e-9
        stop = not is_alpha1
        t_max = args.t_max or (T_MAX_ALPHA1 if is_alpha1 else T_MAX)

        for run_index, seed in stored_runs(alpha):
            if args.runs is not None and run_index not in args.runs:
                continue
            run_one(alpha, run_index, seed, device, args.num_test,
                    t_max, stop, args.stop_on)

        aggregate_alpha(alpha, t_max, stop, args.stop_on)


if __name__ == "__main__":
    main()

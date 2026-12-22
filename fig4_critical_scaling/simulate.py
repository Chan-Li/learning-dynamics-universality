"""Fig. 4: SGD simulations near the interpolation threshold alpha = N/n = 1.

    python simulate.py                              # all 580 runs (use a GPU)
    python simulate.py --alpha 0.98 --run 0 1 2     # three runs at one alpha
    python simulate.py --alpha 0.98 --aggregate     # only rebuild statistics.pt

The runs and their seeds are listed in seeds.csv. Writes data/alpha_<alpha>/run<k>_seed<seed>.pt
and, once all runs of an alpha exist, data/alpha_<alpha>/statistics.pt. Existing runs are
skipped, so an interrupted job can simply be restarted, and different alphas can run as
separate jobs.

Stopping rule (alpha != 1): the generalization error is averaged over consecutive windows of
length 2e4. A run stops when the relative change between two windows is below 2e-4 at two
consecutive checks, with 1e5 <= t <= 2.5e6. Runs at alpha = 1 have a fixed length t = 1e6.
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rfm.model_torch import RandomFeatureModel  # noqa: E402

D, N_TRAIN = 10_000, 5_000
PARAMS = dict(gamma=0.5, lr=0.1, lam=0.0, F1_sq=1.0, tau_sq=0.5, Fstar_sq=0.5)
NUM_TEST = 10_000
TEST_SEED_OFFSET = 1_000_000                                 # the test set has its own generator

SAVE_EVERY = 1_000                                           # updates between saved points (time 100)
T_MIN, T_MAX, T_CRITICAL = 1.0e5, 2.5e6, 1.0e6
WINDOW, TOLERANCE, CONSECUTIVE = 2.0e4, 2e-4, 2


def read_seeds():
    """{alpha: [(run, seed), ...]} from seeds.csv."""
    seeds = {}
    with open(HERE / "seeds.csv") as fh:
        for row in csv.DictReader(fh):
            seeds.setdefault(float(row["alpha"]), []).append((int(row["run"]), int(row["seed"])))
    return seeds


@torch.no_grad()
def simulate(alpha, run, seed, device, t_max):
    lr, N = PARAMS["lr"], round(alpha * N_TRAIN)
    fixed_length = N == N_TRAIN
    if t_max is None:
        t_max = T_CRITICAL if fixed_length else T_MAX
    steps, window = round(t_max / lr), round(WINDOW / (SAVE_EVERY * lr))

    model = RandomFeatureModel(d=D, N=N, n=N_TRAIN, seed=seed, device=device, **PARAMS)
    Phi, y = model.features(model.X_train), model.y_train
    model.X_train = None

    train_rng = model.rng
    model.rng = torch.Generator(device=model.device).manual_seed(seed + TEST_SEED_OFFSET)
    X_test, y_test = model.sample_data(NUM_TEST)
    model.rng = train_rng
    Phi_test = model.features(X_test)
    del X_test
    model.V = None                                           # all labels are made

    sqrt_N, records, changes = math.sqrt(N), [], []
    residual = Phi @ model.a / sqrt_N - y

    def record(step):
        C, C_theta, m = model.order_parameters()
        eg = torch.mean((y_test - Phi_test @ model.a / sqrt_N) ** 2).item()
        eg_formula = (model.sigma_y_sq + model.mustar_sq * C + model.mu1**2 * C_theta
                      - 2.0 * math.sqrt(model.psi1) * m)
        records.append((step, step * lr, torch.mean(residual**2).item(), eg, eg_formula, C, C_theta, m))

    record(0)
    start, stable = time.time(), 0
    for step in range(1, steps + 1):
        batch = (torch.rand(model.n, 1, generator=model.rng, device=model.device, dtype=model.dtype)
                 < model.gamma).to(model.dtype)
        model.a -= lr * (Phi.T @ (batch * residual) / sqrt_N + model.lam * model.a)
        residual = Phi @ model.a / sqrt_N - y
        if step % SAVE_EVERY and step != steps:
            continue
        record(step)
        if len(records) % 100 == 0:
            print(f"  t = {step * lr:9.0f}  eps_g = {records[-1][3]:.4f}  {(time.time() - start) / 60:.1f} min", flush=True)

        # stopping rule, checked once per window
        count = len(records)
        if fixed_length or step * lr < T_MIN or count < 2 * window or (count - 1) % window:
            continue
        eg = torch.tensor([r[3] for r in records[-2 * window:]], dtype=torch.float64)
        last, previous = eg[window:].mean().item(), eg[:window].mean().item()
        changes.append(abs(last - previous) / abs(last))
        stable = stable + 1 if changes[-1] < TOLERANCE else 0
        if stable == CONSECUTIVE:
            break

    if not fixed_length and stable < CONSECUTIVE:
        print(f"  WARNING: not stationary at t = {records[-1][1]:.0f}")
    names = ("epoch", "time", "train_error", "eg", "eg_formula", "C", "C_theta", "m")
    out = {k: torch.tensor(v, dtype=torch.float64) for k, v in zip(names, zip(*records))}
    out["epoch"] = out["epoch"].to(torch.int64)
    out.update(d=D, N=N, n=N_TRAIN, alpha=N / N_TRAIN, **PARAMS, mu1=model.mu1, mustar_sq=model.mustar_sq,
               kappa=model.kappa, num_test=NUM_TEST, run_index=run, seed=seed, test_seed=seed + TEST_SEED_OFFSET,
               t_stop=records[-1][1], stopped_stable=stable == CONSECUTIVE,
               rel_changes=torch.tensor(changes, dtype=torch.float64))
    return out


def aggregate(folder, runs):
    """Mean and standard deviation over the runs of one alpha -> statistics.pt."""
    files = [folder / f"run{run:02d}_seed{seed}.pt" for run, seed in runs]
    missing = sum(not f.exists() for f in files)
    if missing:
        print(f"{folder.name}: {missing} of {len(files)} runs missing, statistics.pt not written")
        return
    data = [torch.load(f, map_location="cpu", weights_only=True) for f in files]
    longest = max(data, key=lambda r: len(r["time"]))
    length = len(longest["time"])
    stats = dict(alpha=longest["alpha"], num_runs=len(data), gamma=longest["gamma"], time=longest["time"],
                 seeds=torch.tensor([r["seed"] for r in data]))
    for key, name in [("eg", "eg"), ("eg_formula", "eg_formula"), ("train_error", "train")]:
        # runs that stopped earlier keep their last value
        x = torch.stack([torch.cat([r[key], r[key][-1:].expand(length - len(r[key]))]) for r in data]).double()
        stats[name + "_mean"], stats[name + "_std"] = x.mean(0), x.std(0, correction=0)
    torch.save(stats, folder / "statistics.pt")
    print(f"{folder.name}: statistics.pt written ({len(data)} runs)")


def main():
    seeds = read_seeds()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alpha", nargs="+", type=float, choices=sorted(seeds), metavar="ALPHA", default=sorted(seeds))
    ap.add_argument("--run", nargs="+", type=int, help="run indices 0-19 (default: all)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--t-max", type=float, help="shorter runs, for a quick test")
    ap.add_argument("--aggregate", action="store_true", help="do not simulate, only rebuild statistics.pt")
    ap.add_argument("--out-dir", type=Path, default=HERE / "data")
    args = ap.parse_args()
    if torch.device(args.device).type == "cuda":
        torch.set_float32_matmul_precision("high")

    for alpha in args.alpha:
        folder = args.out_dir / f"alpha_{alpha:.4f}"
        folder.mkdir(parents=True, exist_ok=True)
        for run, seed in [] if args.aggregate else seeds[alpha]:
            path = folder / f"run{run:02d}_seed{seed}.pt"
            if (args.run is not None and run not in args.run) or path.exists():
                continue
            print(f"alpha = {alpha:.4f}, run {run}, seed {seed}, {args.device}", flush=True)
            torch.save(simulate(alpha, run, seed, args.device, args.t_max), path)
        aggregate(folder, seeds[alpha])


if __name__ == "__main__":
    main()

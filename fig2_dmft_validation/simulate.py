"""Fig. 2: SGD simulations and the DMFT solution for each of them.

    python simulate.py                              # all 60 runs
    python simulate.py --size 1000 3000 --runs 1    # first run at N = 1000, n = 3000

Writes data/N<N>_n<n>/seed<seed>.npz. Existing files are skipped.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rfm import DMFT, RandomFeatureModel  # noqa: E402

SIZES = [(1000, 1000), (3000, 1000), (1000, 3000)]          # (N, n)
PARAMS = dict(d=2000, lam=0.01, gamma=0.8, F1_sq=1.0, tau_sq=0.5, Fstar_sq=0.5, lr=0.1)
STEPS = 200                                                  # t = 20
NUM_RUNS = 20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", nargs=2, type=int, metavar=("N", "n"), help="only this size")
    ap.add_argument("--runs", type=int, default=NUM_RUNS, help="number of runs per size (default 20)")
    ap.add_argument("--out-dir", type=Path, default=HERE / "data")
    args = ap.parse_args()

    rng = np.random.default_rng(15)
    for N, n in SIZES:
        seeds = rng.choice(np.arange(1000), size=NUM_RUNS, replace=False)
        if args.size and (N, n) != tuple(args.size):
            continue
        folder = args.out_dir / f"N{N}_n{n}"
        folder.mkdir(parents=True, exist_ok=True)
        for seed in seeds[:args.runs]:
            path = folder / f"seed{seed}.npz"
            if path.exists():
                print("exists, skipped:", path)
                continue
            start = time.time()
            model = RandomFeatureModel(N=N, n=n, seed=int(seed), weights_first=True, **PARAMS)
            dmft = DMFT.physical(model, STEPS)               # before training: uses the initial weights
            test, train = model.train(STEPS)
            dmft_test, dmft_train = dmft.solve()
            np.savez(path, test_error=test, train_error=train, dmft_test_error=dmft_test,
                     dmft_train_error=dmft_train, N=N, n=n, seed=seed, **PARAMS)
            print(f"N={N} n={n} seed={seed}: final test error {test[-1]:.4f} (SGD), "
                  f"{dmft_test[-1]:.4f} (DMFT), {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()

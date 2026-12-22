"""SGD simulations and DMFT solutions for Fig. 2 (20 runs for each (N, n)).

    python run.py                                   # everything
    python run.py --size 1000 1000 --max-runs 1     # one run
"""
import argparse
import os

import numpy as np

from rfm import RFM_DMFT_model

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = [(1000, 1000), (3000, 1000), (1000, 3000)]      # (N, n)
D, NUM_SEEDS = 2000, 20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", nargs=2, type=int, default=None, metavar=("N", "n"))
    ap.add_argument("--max-runs", type=int, default=NUM_SEEDS)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "data"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rng = np.random.default_rng(15)
    for N, n in SIZES:
        seeds = rng.choice(np.arange(1000), size=NUM_SEEDS, replace=False)      # always drawn, to keep the seed order
        if args.size is not None and (N, n) != tuple(args.size):
            continue
        for seed in seeds[:args.max_runs]:
            model = RFM_DMFT_model(d=D, N=N, n=n, epochs=200, lam=0.01, gamma=0.8,
                                   F1_sq=1.0, tau_sq=0.5, Fstar_sq=0.5, activation=np.tanh, lr=0.1,
                                   input_distribution="gaussian", theta_distribution="gaussian",
                                   nonlinear_fn=None, seed=int(seed))
            history = model.train(num_test=10000)
            model.loop(damp=False)
            np.savez(os.path.join(args.out_dir, f"run_d{D}_N{N}_n{n}_seed{seed}.npz"),
                     NN_test_curve=np.array(history["test_error"], float),
                     NN_train_curve=np.array(history["train_error"], float),
                     DMFT_test_curve=np.array(model.eg, float).flatten(),
                     DMFT_train_curve=np.array(model.et, float).flatten(),
                     m=model.m, d=D, N=N, n=n, seed=seed, lam=model.lam, gamma=model.gamma, lr=model.lr)
            print(f"N={N} n={n} seed={seed}: test {history['test_error'][-1]:.4f} (SGD) {model.eg[-1, 0]:.4f} (DMFT)", flush=True)
        if args.max_runs >= NUM_SEEDS:
            np.savez(os.path.join(args.out_dir, f"seeds_d{D}_N{N}_n{n}.npz"), seeds=seeds)


if __name__ == "__main__":
    main()

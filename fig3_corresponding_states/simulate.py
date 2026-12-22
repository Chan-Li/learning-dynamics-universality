"""Fig. 3: SGD simulations of the six models.

    python simulate.py                                # all 120 runs
    python simulate.py --model gamma --seeds 615      # one run

Writes data/<model>/seed<seed>.npz. Existing files are skipped.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rfm import GaussianCovariateModel, RandomFeatureModel, activation_moments, hermite_activation  # noqa: E402

STEPS = 200                                                  # t = 20
BASE = dict(d=2000, N=3000, n=1000, lam=0.01, gamma=1.0, F1_sq=1.0, tau_sq=0.5, Fstar_sq=0.5, lr=0.1)

# parameters that differ from the base model
CHANGES = {
    "base": dict(),
    "size": dict(d=3000, N=4500, n=1500),
    "teacher": dict(tau_sq=1.0, Fstar_sq=0.0),
    "kappa": dict(lam=0.02),                                 # and the activation, see build()
    "gcm": dict(),                                           # Gaussian covariate model
    "gamma": dict(gamma=0.5, lam=0.005),
}


def draw_seeds(rng_seed, size):
    return [int(s) for s in np.random.default_rng(rng_seed).choice(np.arange(1000), size=size, replace=False)]


SEEDS = {name: draw_seeds(21, 20) if name in ("base", "gamma") else draw_seeds(0, 10) + draw_seeds(21, 10)
         for name in CHANGES}


def build(name, seed):
    """The model `name` with the given seed, and the name of its activation."""
    params = {**BASE, **CHANGES[name]}
    if name == "gcm":
        return GaussianCovariateModel(seed=seed, **params), "tanh"
    if name == "teacher":
        return RandomFeatureModel(seed=seed, weights_first=True, **params), "tanh"
    if name == "kappa":
        # kappa = 2 kappa_0: linear and quadratic Hermite modes with mu_1^2 and mu_*^2 both twice
        # those of tanh. The initial weights are rescaled to keep C*(0,0) at its base value.
        _, mu1, mustar_sq = activation_moments(np.tanh, np.random.default_rng(0))
        C0_scale = params["N"] / params["d"] * mu1**2 * params["F1_sq"] / (mu1**2 + mustar_sq) ** 2
        activation = hermite_activation(np.sqrt(2) * mu1, np.sqrt(2 * mustar_sq))
        return (RandomFeatureModel(seed=seed, activation=activation, C0_scale_ref=C0_scale, **params),
                "sqrt(2) mu1 z + sqrt(2) mustar (z^2-1)/sqrt(2)")
    return RandomFeatureModel(seed=seed, **params), "tanh"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", choices=list(CHANGES), default=list(CHANGES))
    ap.add_argument("--seeds", nargs="+", type=int, help="default: the 20 seeds used in the paper")
    ap.add_argument("--out-dir", type=Path, default=HERE / "data")
    args = ap.parse_args()

    for name in args.model:
        folder = args.out_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds or SEEDS[name]:
            path = folder / f"seed{seed}.npz"
            if path.exists():
                print("exists, skipped:", path)
                continue
            start = time.time()
            model, activation = build(name, seed)
            test, train = model.train(STEPS)
            np.savez(path, test_error=test, train_error=train, activation=activation, seed=seed,
                     **{**BASE, **CHANGES[name]})
            print(f"{name} seed {seed}: final test error {test[-1]:.4f}, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()

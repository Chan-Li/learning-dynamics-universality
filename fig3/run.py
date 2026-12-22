"""SGD simulations for Fig. 3: one .npz per run, in data/<case>/.

    python run.py                          # all cases, all seeds
    python run.py --case case5 --seeds 615 # a single run
"""
import argparse
import importlib.util
import os
import time

import numpy as np

from gcm import GaussianCovariateModel
from rfm import RandomFeatureModel, construct_activation

HERE = os.path.dirname(os.path.abspath(__file__))

# case2 was run with the model class of Fig. 2. It draws the initial weights
# before the activation moments, so the same seed gives a different realization.
_spec = importlib.util.spec_from_file_location("rfm_fig2", os.path.join(HERE, "..", "fig2", "rfm.py"))
_fig2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fig2)

BASE = dict(d=2000, N=3000, n=1000, epochs=200, lam=0.01, gamma=1.0, F1_sq=1.0,
            tau_sq=0.5, Fstar_sq=0.5, lr=0.1,
            input_distribution="gaussian", theta_distribution="gaussian", nonlinear_fn=None)


def draw(rng_seed, size):
    return [int(s) for s in np.random.default_rng(rng_seed).choice(np.arange(1000), size=size, replace=False)]


# case: (model class, parameters that differ from BASE, seeds)
CASES = {
    "base": (RandomFeatureModel, dict(), draw(21, 20)),
    "case1": (RandomFeatureModel, dict(d=3000, N=4500, n=1500), draw(0, 10) + draw(21, 10)),
    "case2": (_fig2.RandomFeatureModel, dict(tau_sq=1.0, Fstar_sq=0.0), draw(0, 10) + draw(21, 10)),
    "case3": (RandomFeatureModel, dict(lam=0.02), draw(0, 10) + draw(21, 10)),   # kappa = 2 kappa_0
    "case4": (GaussianCovariateModel, dict(), draw(0, 10) + draw(21, 10)),       # GCM
    "case5": (RandomFeatureModel, dict(gamma=0.5, lam=0.005), draw(21, 20)),
}


def cached_predict(self, X):
    """predict() with the fixed test features computed once (same numbers, much faster)."""
    if getattr(self, "_cX", None) is not X:
        self._cX, self._cPhi = X, self.feature_matrix(X)
    return self._cPhi @ self.a / np.sqrt(self.N)


for _cls in (RandomFeatureModel, _fig2.RandomFeatureModel):
    _cls.predict = cached_predict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", nargs="+", default=list(CASES), choices=list(CASES))
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="default: the seeds used in the paper")
    ap.add_argument("--lam", type=float, default=None, help="override the regularization strength")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "data"))
    args = ap.parse_args()

    for case in args.case:
        Model, changes, seeds = CASES[case]
        p = {**BASE, **changes}
        if args.lam is not None:
            p["lam"] = args.lam
        activation, extra, name = np.tanh, {}, "tanh"
        if case == "case3":
            # kappa = 2 kappa_0: linear and quadratic Hermite modes with mu_1^2 and
            # mu_*^2 both doubled; initial weights rescaled to keep C*(0,0) fixed.
            # The base moments are Monte Carlo estimates from an unseeded model.
            ref = RandomFeatureModel(activation=np.tanh, **BASE)
            activation = construct_activation(0, ref.mu1 * np.sqrt(2), np.sqrt(ref.mustar_sq) * np.sqrt(2))
            extra = dict(C0_scale_base=ref.C0_scale)
            name = "hermite2: sqrt2*mu1*z + sqrt2*mustar*He2(z)"
        os.makedirs(os.path.join(args.out_dir, case), exist_ok=True)
        for seed in args.seeds or seeds:
            out = os.path.join(args.out_dir, case, f"RFM_d{p['d']}_N{p['N']}_n{p['n']}_seed{seed}.npz")
            if os.path.exists(out):
                print("exists, skipped:", out)
                continue
            t0 = time.time()
            h = Model(activation=activation, seed=seed, **p, **extra).train(num_test=10000)
            np.savez(out, test_error=np.array(h["test_error"], float), train_error=np.array(h["train_error"], float),
                     activation=name, seed=seed, **{k: ("None" if v is None else v) for k, v in p.items()})
            print(f"{case} seed {seed}: {time.time() - t0:.0f} s, final test error {h['test_error'][-1]:.4f}", flush=True)


if __name__ == "__main__":
    main()

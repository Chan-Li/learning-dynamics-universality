"""Fig. 3: solution of the reduced DMFT equations (black curves).

    python solve_dmft.py        # writes data/dmft.npz

The equations are solved for the initial conditions of 10 realizations of the model `kappa`;
the figure shows their average. In reduced variables all models share the same curves.
"""
import argparse
from pathlib import Path

import numpy as np

from simulate import STEPS, build, draw_seeds
from rfm import DMFT

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--output", type=Path, default=HERE / "data" / "dmft.npz")
    args = ap.parse_args()
    test, train = [], []
    for seed in draw_seeds(10, 10)[:args.runs]:
        model, _ = build("kappa", seed)
        eg, et = DMFT.reduced(model, STEPS).solve()
        test.append(eg)
        train.append(et)
        print(f"seed {seed}: final reduced errors {eg[-1]:.4f} (generalization), {et[-1]:.4f} (training)", flush=True)
    np.savez(args.output, test_error=np.array(test), train_error=np.array(train))
    print("wrote", args.output)


if __name__ == "__main__":
    main()

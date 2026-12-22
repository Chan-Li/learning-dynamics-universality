"""Reduced DMFT curves of Fig. 3 (10 random initial conditions, kappa = 2 kappa_0). Run from this directory."""
import os
import numpy as np

from rfm import RFM_DMFT_model, construct_activation
from tqdm import tqdm

if __name__ == "__main__":


    rng = np.random.default_rng(10)

    num_seeds = 10
    seed_pool = np.arange(1000)

    d = 2000

    param_list = [
        # (1000, 1000),
        (3000, 1000),
        # (1000, 3000),
    ]

    for N, n in param_list:

        seeds = rng.choice(
            seed_pool,
            size=num_seeds,
            replace=False,
        )

        print(f"\nRunning d={d}, N={N}, n={n}")
        print("Seeds =", seeds)

        # ==========================================
        # save all seeds
        # ==========================================

        model_params = dict(
                d=d,
                N=N,
                n=n,
                epochs=200,
                lam=0.01,
                gamma=1.0,
                F1_sq=1.0,
                tau_sq=0.5,
                Fstar_sq=0.5,
                activation="tanh",
                lr=0.1,
                input_distribution="gaussian",
                theta_distribution="gaussian",
                nonlinear_fn="None",
            )
        base = RFM_DMFT_model(
                d=model_params["d"],
                N=model_params["N"],
                n=model_params["n"],
                epochs=model_params["epochs"],
                lam=model_params["lam"],
                gamma=model_params["gamma"],
                F1_sq=model_params["F1_sq"],
                tau_sq=model_params["tau_sq"],
                Fstar_sq=model_params["Fstar_sq"],
                activation=np.tanh,
                lr=model_params["lr"],
                input_distribution=model_params["input_distribution"],
                theta_distribution=model_params["theta_distribution"],
                nonlinear_fn=None,
            )
        # activation=np.tanh
        activation=construct_activation(0, base.mu1*np.sqrt(2), np.sqrt(base.mustar_sq)*np.sqrt(2))
        # ==========================================
# store all seeds
# ==========================================

    all_test_error = []
    all_train_error = []

    for seed in (seeds):

        model = RFM_DMFT_model(
                d=model_params["d"],
                N=model_params["N"],
                n=model_params["n"],
                epochs=model_params["epochs"],
                lam=model_params["lam"]*2.0,
                gamma=model_params["gamma"],
                F1_sq=model_params["F1_sq"],
                tau_sq=model_params["tau_sq"],
                Fstar_sq=model_params["Fstar_sq"],
                activation=activation,
                lr=model_params["lr"],
                input_distribution=model_params["input_distribution"],
                theta_distribution=model_params["theta_distribution"],
                nonlinear_fn=None,
                seed=seed,
                C0_scale_base =base.C0_scale
            )
        model.loop(damp=False)

        test_error = np.array(model.eg, dtype=float)
        train_error = np.array(model.et, dtype=float)

        all_test_error.append(test_error)
        all_train_error.append(train_error)

    # ==========================================
    # convert to arrays
    # shape = (num_seeds, epochs)
    # ==========================================

    all_test_error = np.array(all_test_error)
    all_train_error = np.array(all_train_error)

    # ==========================================
    # make save directory
    # ==========================================

    os.makedirs("data/DMFT", exist_ok=True)

    # ==========================================
    # save
    # ==========================================

    np.save(
        "data/DMFT/test_error.npy",
        all_test_error,
    )

    np.save(
        "data/DMFT/train_error.npy",
        all_train_error,
    )

    print("Saved:")
    print("test_error shape =", all_test_error.shape)
    print("train_error shape =", all_train_error.shape)

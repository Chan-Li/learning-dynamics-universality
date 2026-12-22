# DATA_STABLE

Steady-state runs for Figure 3. The generalization error `eg` is measured
on a fixed test set of 10^4 fresh samples from the same teacher (own
generator, seed + 10^6, so it does not change the training trajectory).

## Contents

28 alphas x 20 runs (560 `run_*.pt`) and 28 `statistics_*.pt`:

- fitted in (a): 0.955-0.98 and 1.02-1.045 (step 0.005)
- only in (c) and (d): 0.985 and 1.015
- plotted but not fitted in (a): 0.80, 0.85, 0.88, 0.90, 0.92, 0.93, 0.94
  and 1.06, 1.07, 1.08, 1.10, 1.12, 1.15, 1.20

The seeds are in `../../EVALUATION/MANIFEST.csv`, except alpha = 0.955,
which uses 20 fresh seeds (`*_newseeds40_*`, MASTER_SEED 40 in
`../../EVALUATION/run_batch2.py`).

## Model and stopping criterion

d = 10^4, n = 5000, N = alpha n, gamma = 0.5, lr = 0.1, lambda = 0,
tau^2 = F*^2 = 0.5, Gaussian inputs and features, CUDA (DSMLP).

Each run stops when the relative change of the test-set eps_g over a
window of 2 x 10^4 is below 2 x 10^-4 at 2 consecutive checks, not before
T_MIN = 10^5, with a cap of T_MAX = 2.5 x 10^6. All 560 runs met the
criterion (`stopped_stable = True`).

Made by `../../EVALUATION/run_rfm_eval.py` (2026-10-20 to 10-25) and
`../../EVALUATION/run_batch2.py` (2026-10-25 to 11-03).

## Fields

`run_*.pt`: `eg` = test-set error (`eg_test` repeats it), `eg_formula` =
order-parameter value s2 + mu*^2 C + mu1^2 C_theta - 2 sqrt(psi1) m,
kept for reference; `time`, `train_error`, `C`, `C_theta`, `m`, model
parameters, `seed`, `test_seed`, `t_stop`, `stopped_stable`.

`statistics_*.pt`: mean and std over the 20 runs, `eg_mean` / `eg_std`
test set (`eg_source = "eg_test"`), `eg_formula_mean` / `eg_formula_std`
order parameters.

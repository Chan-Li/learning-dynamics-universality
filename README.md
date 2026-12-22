# Universality and equivalence classes in machine learning dynamics

Code and data for the paper

> **Universality and Equivalence Classes in Machine Learning Dynamics**
> Chan Li and Nigel Goldenfeld (2026)

We study random feature models (RFMs) trained by stochastic gradient descent, using
dynamical mean-field theory (DMFT). This repository contains the finite-size simulations,
the numerical DMFT solvers, the data shown in the figures, and the plotting scripts.

## Installation

```bash
pip install -r requirements.txt
```

Python >= 3.9. PyTorch is needed only for Fig. 4. A CUDA GPU is strongly recommended for
the Fig. 4 simulations; plotting runs on a laptop.

## Reproducing the figures

Each folder holds one figure of the paper. Run the scripts from inside the folder.

| Figure | Content | Plot | Output | Simulation |
|---|---|---|---|---|
| 1 | schematic (no data) | `fig1/make_schematic.py fig1.pdf` | `fig1.pdf` | none |
| 2 | DMFT vs. finite-size RFM | `fig2/plot.py` | `fig2.pdf` | `fig2/run.py` |
| 3 | corresponding-state collapse | `fig3/plot.py` | `fig3.pdf` | `fig3/run.py`, `fig3/run_dmft.py` |
| 4 | critical scaling near N/n = 1 | `fig4/figure_2x2.py` | `figure_2x2.pdf` | `fig4/EVALUATION/run_rfm_eval.py`, `run_batch2.py` |

```bash
cd fig4 && python figure_2x2.py      # also prints the fitted values and their errors
```

## Parameters

Common to all runs: tanh activation, Gaussian inputs and feature directions, F_1^2 = 1,
learning rate 0.1, 20 independent runs per setting. Unless listed otherwise,
F_*^2 = tau^2 = 0.5. Time is t = (number of updates) x 0.1.

| Figure | d | N | n | gamma | lambda |
|---|---|---|---|---|---|
| 2 | 2000 | 1000, 3000, 1000 | 1000, 1000, 3000 | 0.8 | 0.01 |
| 3 | 2000 | 3000 | 1000 | 1 | 0.01 |
| 4 | 10000 | alpha x n, 0.80 <= alpha <= 1.20 | 5000 | 0.5 | 0 |

Models in Fig. 3 (folders `fig3/data/<case>`), with the changes relative to `base`:

| Case | Change |
|---|---|
| `case1` | d, N, n multiplied by 1.5 |
| `case2` | tau^2 = 1, F_*^2 = 0 |
| `case3` | kappa and lambda doubled (linear + quadratic Hermite activation), initial weights rescaled |
| `case4` | Gaussian covariate model |
| `case5` | gamma = 0.5, lambda = 0.005 |

## Notes on the data

* **`fig2/data`**: training and generalization errors of every run (`NN_*`: simulation,
  `DMFT_*`: theory). The two-time correlation matrices are not stored; `run.py` recomputes them.
* **`fig3/data`**: the fields `lam` and `activation` are not reliable in some files. Runs
  written by the original notebook store the base values (0.01, tanh) also for `case3`
  and `case5`. The values actually used are those in the table above and in `run.py`.
* **`fig3`, `case3`**: the doubled activation is built from Monte Carlo moments of an
  unseeded reference model, so re-runs agree with the stored data only to about 10^-3-10^-2.
* **`fig4/DATA`**: stopping criterion, seeds, and file fields are described in the README
  files of `DATA_STABLE` and `CRITICAL`. PyTorch random streams depend on the device, so
  the stored runs can be reproduced seed by seed only on CUDA.
* **Notation in `fig4`**: in the code and its printout, `A_-`, `A_+` are D_-, D_+ of the
  paper and `s_-`, `s_+` are 1/g_-, 1/g_+.

## License

MIT, see [LICENSE](LICENSE).

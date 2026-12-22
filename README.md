# Universality and equivalence classes in machine learning dynamics

Code and data for

> **Universality and Equivalence Classes in Machine Learning Dynamics**
> Chan Li and Nigel Goldenfeld (2026)

We study random feature models (RFMs) trained by stochastic gradient descent (SGD), using
dynamical mean-field theory (DMFT). This repository contains the simulations, the DMFT solver,
the data behind every figure, and the plotting scripts.

## Quick start

```bash
git clone https://github.com/Chan-Li/learning-dynamics-universality.git
cd learning-dynamics-universality
pip install -r requirements.txt
./make_figures.sh
```

This redraws all four figures from the stored data in under a minute. No simulation is needed.

| Figure | Folder | Redraw from stored data | Regenerate the data | Time to regenerate |
|---|---|---|---|---|
| 1 | `fig1_schematic` | `python plot.py` | no data | |
| 2 | `fig2_dmft_validation` | `python plot.py` | `python simulate.py` | about 6 min, CPU |
| 3 | `fig3_corresponding_states` | `python plot.py` | `python simulate.py`, `python solve_dmft.py` | about 10 min, CPU |
| 4 | `fig4_critical_scaling` | `python plot.py` | `python simulate.py` | days, GPU |

The figure is written next to the script, as `fig1.pdf` to `fig4.pdf`. Every script prints its
options with `--help`. Simulations skip runs that already exist in `data/`. To regenerate them,
write to a new folder with `--out-dir`, or delete the old files first.

Python 3.9 or later. PyTorch is used only for Fig. 4. Tested with Python 3.11, NumPy 2.4,
SciPy 1.16, Matplotlib 3.10 and PyTorch 2.9.

## Layout

```
rfm/                          shared code
  model.py                    SGD simulation of the RFM and of the Gaussian covariate model
  dmft.py                     DMFT solver, in physical and in reduced variables
  model_torch.py              the same RFM in PyTorch, for the GPU runs of Fig. 4
fig1_schematic/               plot.py
fig2_dmft_validation/         simulate.py  plot.py  data/
fig3_corresponding_states/    simulate.py  solve_dmft.py  plot.py  data/
fig4_critical_scaling/        simulate.py  analysis.py  plot.py  seeds.csv  data/
make_figures.sh               redraws all figures
```

## Notation

| Paper | Code | Meaning |
|---|---|---|
| $d,\ N,\ n$ | `d`, `N`, `n` | input dimension, number of features, number of training samples |
| $\psi_1,\ \psi_2,\ \alpha$ | `psi1`, `psi2`, `alpha` | $N/d$, $n/d$, $N/n$ |
| $\gamma,\ \lambda,\ \eta$ | `gamma`, `lam`, `lr` | SGD sampling probability, regularization, learning rate |
| $F_1^2,\ F_\star^2,\ \tau^2$ | `F1_sq`, `Fstar_sq`, `tau_sq` | linear signal, nonlinear signal, label noise |
| $\mu_1,\ \mu_\star^2,\ \kappa$ | `mu1`, `mustar_sq`, `kappa` | activation moments, $\kappa=\mu_1^2+\mu_\star^2$ |
| $t$ | `time` | number of updates times $\eta$ |

All runs use $\eta=0.1$, $F_1^2=1$, Gaussian inputs and feature directions, and $10^4$ test samples.
The activation is $\tanh$ unless stated otherwise.

## Figure by figure

### Fig. 1: schematic

```bash
cd fig1_schematic
python plot.py
```

Drawn from formulas. It uses no simulation data.

### Fig. 2: DMFT against finite-size simulations

```bash
cd fig2_dmft_validation
python plot.py                                              # redraw
python simulate.py --out-dir new_data                       # rerun all 60 runs
python simulate.py --size 1000 3000 --runs 1 --out-dir test # rerun one of them
```

* Parameters: $d=2000$; $(N,n)=(1000,1000),(3000,1000),(1000,3000)$; $\gamma=0.8$, $\lambda=0.01$,
  $F_\star^2=\tau^2=0.5$; 200 updates; 20 runs for each size.
* `simulate.py` runs SGD and then solves the DMFT equations with the initial weights of the same run.
* Symbols are means over the runs, error bars are one standard deviation, lines are the mean DMFT solution.
* Data: `data/N<N>_n<n>/seed<seed>.npz` with `test_error`, `train_error` (SGD) and
  `dmft_test_error`, `dmft_train_error` (DMFT), one value per update.

### Fig. 3: corresponding-state collapse

```bash
cd fig3_corresponding_states
python plot.py                                              # redraw
python simulate.py --out-dir new_data                       # rerun all 120 runs
python simulate.py --model gamma --seeds 615 --out-dir test # rerun one of them
python solve_dmft.py --output new_dmft.npz                  # recompute the black curves
```

The base model has $d=2000$, $N=3000$, $n=1000$, $\gamma=1$, $\lambda=0.01$, $F_\star^2=\tau^2=0.5$.
Each other model changes only what is listed. There are 20 runs per model and 200 updates per run.

| `--model` | Legend in the figure | Change |
|---|---|---|
| `base` | Base | |
| `size` | $d=1.5d_0$, ... | $d=3000$, $N=4500$, $n=1500$ |
| `teacher` | $\tau=1$, $F_\star=0$ | $\tau^2=1$, $F_\star^2=0$ |
| `kappa` | $\kappa=2\kappa_0$, $\lambda=2\lambda_0$ | activation with $\mu_1^2$ and $\mu_\star^2$ doubled, $\lambda=0.02$, initial weights rescaled to keep $C^*(0,0)$ |
| `gcm` | GCM | Gaussian covariate model |
| `gamma` | $\gamma=\gamma_0/2$ | $\gamma=0.5$, $\lambda=0.005$, so that $\lambda^*$ is unchanged |

* `plot.py` converts to the reduced variables $t^*=\gamma\kappa t/\alpha$,
  $(\varepsilon_g-\sigma_y^2)/\varepsilon_0$ and $\varepsilon_{\rm tr}/\varepsilon_0$, with $\varepsilon_0=\psi_1\mu_1^2F_1^2/\kappa$.
* `solve_dmft.py` solves the reduced DMFT equations for 10 initial conditions. The figure shows the mean.
* Data: `data/<model>/seed<seed>.npz` with `test_error`, `train_error` and the parameters of the run;
  `data/dmft.npz` with the reduced DMFT errors.

### Fig. 4: critical scaling

```bash
cd fig4_critical_scaling
python plot.py                                              # redraw, and print the fitted values
python analysis.py                                          # print the fitted values only
python simulate.py --alpha 0.98 --run 0 --out-dir new_data  # rerun one run (GPU)
python simulate.py --alpha 0.8 --run 0 --t-max 200 --device cpu --out-dir test   # quick test
```

* Parameters: $d=10^4$, $n=5000$, $N=\alpha n$, $\gamma=0.5$, $\lambda=0$, $F_\star^2=\tau^2=0.5$, single precision.
* There are 29 values of $\alpha$ with 20 runs each. `seeds.csv` lists every run and its seed. The seeds at
  $\alpha=0.955$ and $\alpha=1$ were drawn separately from the others.
* A run with $\alpha\neq1$ stops when $\varepsilon_g$ is stationary. The rule is given at the top of `simulate.py`.
  Runs at $\alpha=1$ have fixed length $t=10^6$.
* For a cluster, start one job per value of `--alpha`. Interrupted jobs can be restarted.

| Panel | Shows | Data used |
|---|---|---|
| (a) | $\varepsilon_g(\infty)^{-1/p}$ against $\alpha$; inset: choice of $p$ | $0.80\le\alpha\le1.20$; fitted for $0.02\le\lvert\alpha-1\rvert\le0.045$ |
| (b) | $\varepsilon_g(t)/t^\omega$; inset: choice of $\omega$ | $\alpha=1$ |
| (c), (d) | collapse onto $\mathcal F(u)$; insets: raw errors | $0.015\le\lvert\alpha-1\rvert\le0.045$ |

The definitions of all fits are at the top of `analysis.py`. The expected output is

```
alpha_c^fit  1.0003  +0.0008 -0.0008
p_best       0.98  +0.03 -0.03
omega_best   0.50  +0.01 -0.01
B            0.364  +0.016 -0.014
slope_-      -0.626  +0.006 -0.006
slope_+      0.611  +0.006 -0.006
D_-          1.597  +0.014 -0.015
D_+          1.636  +0.016 -0.015
g_-          1.661  +0.147 -0.138
g_+          1.742  +0.149 -0.149
```

Data in `data/alpha_<alpha>/`:

* `run<k>_seed<seed>.pt`: one run, saved every $\Delta t=100$. Main fields: `time`, `eg` (generalization error on the
  test set), `eg_formula` (the same error from the order parameters), `train_error`, and the order parameters
  `C`, `C_theta`, `m`.
* `statistics.pt`: mean and standard deviation over the 20 runs. `simulate.py --aggregate` rebuilds it.
* Read a file with `torch.load(path, weights_only=True)`.

## Reproducibility

* **Figs. 2 and 3.** Rerunning a seed gives the stored simulation curves, except for `kappa`. There the activation
  was built from Monte Carlo moments of an unseeded model, so the curves agree to about $4\times10^{-3}$.
  Other NumPy versions or processors can change the last digits.
* **Fig. 4.** PyTorch random numbers depend on the device. The stored runs were made with CUDA. On a CPU the same
  seed gives a different, statistically equivalent run.
* **Figure files.** The fitted values and curves do not depend on the installation. Text positions can shift slightly with
  the FreeType version used by Matplotlib.

## License

MIT, see [LICENSE](LICENSE).

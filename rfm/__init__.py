"""Random feature models trained by SGD: simulations and DMFT solvers.

model        NumPy simulations (Figs. 2 and 3)
dmft         numerical solution of the DMFT equations (Figs. 2 and 3)
model_torch  PyTorch simulation for long runs on a GPU (Fig. 4); imported separately
"""
from .dmft import DMFT
from .model import GaussianCovariateModel, RandomFeatureModel, activation_moments, hermite_activation

__all__ = ["DMFT", "GaussianCovariateModel", "RandomFeatureModel", "activation_moments", "hermite_activation"]

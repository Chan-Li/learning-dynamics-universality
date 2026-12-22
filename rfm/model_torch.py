"""PyTorch version of the random feature model, for the long critical runs of Fig. 4.

Same model as in model.py (Gaussian inputs and features, tanh activation), in single precision.
"""
import math

import torch


class RandomFeatureModel:
    def __init__(self, d, N, n, lam, gamma, F1_sq=1.0, tau_sq=0.5, Fstar_sq=0.5,
                 activation=torch.tanh, lr=0.1, seed=0, device="cpu", dtype=torch.float32):
        self.d, self.N, self.n = d, N, n
        self.psi1, self.psi2 = N / d, n / d
        self.lam, self.gamma, self.lr = lam, gamma, lr
        self.F1_sq, self.tau_sq, self.Fstar_sq = F1_sq, tau_sq, Fstar_sq
        self.sigma_y_sq = F1_sq + tau_sq + Fstar_sq
        self.activation, self.device, self.dtype = activation, torch.device(device), dtype
        self.rng = torch.Generator(device=self.device).manual_seed(int(seed))

        # The order of the random draws fixes the realization of a seed: do not change it.
        beta = self._randn(d, 1)
        self.beta = beta / torch.linalg.vector_norm(beta) * math.sqrt(d * F1_sq)
        self.theta = self._randn(N, d)
        self.V = None
        if Fstar_sq > 0:
            V = self._randn(d, d)
            V = 0.5 * (V + V.T)
            V.diagonal().sub_(torch.trace(V) / d)
            self.V = V
        self.a = self._randn(N, 1)

        z = self._randn(200_000)
        s = activation(z)
        mu0, mu1 = torch.mean(s), torch.mean(z * s)
        self.mu0, self.mu1 = mu0.item(), mu1.item()
        self.mustar_sq = (torch.mean(s**2) - mu0**2 - mu1**2).item()
        self.kappa = self.mu1**2 + self.mustar_sq
        self.teacher_overlap = self.mu1 * (self.theta @ self.beta) / math.sqrt(d)

        self.X_train, self.y_train = self.sample_data(n)

    def _randn(self, *size):
        return torch.randn(*size, generator=self.rng, device=self.device, dtype=self.dtype)

    def sample_data(self, num):
        X = self._randn(num, self.d)
        y = X @ self.beta / math.sqrt(self.d)
        if self.Fstar_sq > 0:
            y = y + math.sqrt(self.Fstar_sq) * torch.sum((X @ self.V) * X, dim=1, keepdim=True) / self.d
        return X, y + math.sqrt(self.tau_sq) * self._randn(num, 1)

    def features(self, X):
        return self.activation(X @ self.theta.T / math.sqrt(self.d))

    def order_parameters(self):
        """C, C_theta and m."""
        C = (torch.sum(self.a * self.a) / self.N).item()
        theta_a = self.theta.T @ self.a
        C_theta = (torch.sum(theta_a * theta_a) / (self.d * self.N)).item()
        m = (self.a.T @ self.teacher_overlap / self.N).item()
        return C, C_theta, m

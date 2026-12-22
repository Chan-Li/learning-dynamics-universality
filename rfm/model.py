"""Finite-size simulations of the random feature model (RFM) and the Gaussian covariate model (GCM).

Student   f(x) = a . sigma(Theta x / sqrt(d)) / sqrt(N),   only a is trained.
Teacher   y = beta . x / sqrt(d) + F_* x^T V x / d + noise,
          |beta|^2 = d F_1^2,  V symmetric, traceless, Gaussian,  noise ~ N(0, tau^2).
SGD       every training sample enters each update independently with probability gamma.
Time      t = (number of updates) x lr.
"""
import numpy as np


def activation_moments(activation, rng, num_samples=200_000):
    """Monte Carlo estimate of mu_0, mu_1 and mu_*^2 for a standard Gaussian input."""
    z = rng.normal(0.0, 1.0, size=(num_samples,))
    s = activation(z)
    mu0 = np.mean(s)
    mu1 = np.mean(z * s)
    return mu0, mu1, np.mean(s**2) - mu0**2 - mu1**2


def hermite_activation(mu1, mustar):
    """Activation mu1 z + mustar (z^2 - 1)/sqrt(2), with prescribed mu_1 and mu_*."""
    return lambda z: mu1 * z + mustar * ((z**2 - 1.0) / np.sqrt(2.0))


class RandomFeatureModel:
    """RFM with Gaussian inputs and Gaussian feature directions.

    C0_scale_ref : if given, the initial weights are rescaled so that the reduced initial
        variance C*(0,0) equals that of a model whose correlation scale is C0_scale_ref.
    weights_first : draw the initial weights before the activation moments. This only changes
        which realization a seed gives; it is needed to reproduce part of the stored runs.
    """

    def __init__(self, d, N, n, lam, gamma, F1_sq=1.0, tau_sq=0.5, Fstar_sq=0.5,
                 activation=np.tanh, lr=0.1, seed=None, C0_scale_ref=None, weights_first=False):
        self.d, self.N, self.n = d, N, n
        self.psi1, self.psi2, self.alpha = N / d, n / d, N / n
        self.lam, self.gamma, self.lr = lam, gamma, lr
        self.F1_sq, self.tau_sq, self.Fstar_sq = F1_sq, tau_sq, Fstar_sq
        self.sigma_y_sq = F1_sq + tau_sq + Fstar_sq
        self.activation = activation
        self.rng = np.random.default_rng(seed)

        # The order of the random draws fixes the realization of a seed: do not change it.
        beta = self.rng.normal(0.0, 1.0, size=(d, 1))
        self.beta = beta / np.linalg.norm(beta) * np.sqrt(d * F1_sq)
        self.theta = self.rng.normal(0.0, 1.0, size=(N, d))
        if Fstar_sq > 0:
            V = self.rng.normal(0.0, 1.0, size=(d, d))
            V = 0.5 * (V + V.T)
            self.V = V - np.trace(V) / d * np.eye(d)
        if weights_first:
            self.a = self.rng.normal(0.0, 1.0, size=(N, 1))
        self.mu0, self.mu1, self.mustar_sq = activation_moments(activation, self.rng)
        assert abs(self.mu0) < 5e-2, "the activation must be centered"
        self.kappa = self.mu1**2 + self.mustar_sq

        # scales of the reduced variables (corresponding states)
        self.m_scale = np.sqrt(self.psi1) * self.mu1**2 * F1_sq / self.kappa
        self.C0_scale = self.psi1 * self.mu1**2 * F1_sq / self.kappa**2
        self.error_scale = self.psi1 * self.mu1**2 * F1_sq / self.kappa
        if not weights_first:
            ratio = 1.0 if C0_scale_ref is None else np.sqrt(self.C0_scale / C0_scale_ref)
            self.a = self.rng.normal(0.0, ratio, size=(N, 1))

        # initial order parameters, used as initial conditions of the DMFT equations
        self.C_init = (self.a.T @ self.a / N).item()
        self.C_theta_init = np.sum((self.theta.T @ self.a) ** 2) / (d * N)
        self.m_init = (self.a.T @ (self.mu1 * self.theta @ self.beta / np.sqrt(d)) / N).item()

        self.X_train, self.y_train = self.sample_data(n)

    def sample_data(self, num):
        X = self.rng.normal(0.0, 1.0, size=(num, self.d))
        y = X @ self.beta / np.sqrt(self.d)
        if self.Fstar_sq > 0:
            y = y + np.sqrt(self.Fstar_sq) * np.sum((X @ self.V) * X, axis=1, keepdims=True) / self.d
        else:
            y = y + np.zeros((num, 1))
        return X, y + self.rng.normal(0.0, np.sqrt(self.tau_sq), size=(num, 1))

    def features(self, X):
        return self.activation(X @ self.theta.T / np.sqrt(self.d))

    def train(self, steps, num_test=10_000):
        """Run SGD. Returns the test and training errors before each update, shape (steps,)."""
        Phi = self.features(self.X_train)
        X_test, y_test = self.sample_data(num_test)
        Phi_test = self.features(X_test)
        del X_test

        test_error, train_error = np.empty(steps), np.empty(steps)
        for step in range(steps):
            residual = Phi @ self.a / np.sqrt(self.N) - self.y_train
            train_error[step] = np.mean(residual**2)
            test_error[step] = np.mean((y_test - Phi_test @ self.a / np.sqrt(self.N)) ** 2)
            batch = self.rng.binomial(n=1, p=self.gamma, size=(self.n, 1))
            self.a -= self.lr * (Phi.T @ (batch * residual) / np.sqrt(self.N) + self.lam * self.a)
        return test_error, train_error


class GaussianCovariateModel(RandomFeatureModel):
    """GCM: the features are replaced by mu_1 Theta x / sqrt(d) + mu_* e, with e ~ N(0, 1)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, weights_first=True, **kwargs)

    def features(self, X):
        Z = X @ self.theta.T / np.sqrt(self.d)
        return self.mu1 * Z + np.sqrt(self.mustar_sq) * self.rng.normal(0.0, 1.0, size=Z.shape)

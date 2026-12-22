"""Gaussian covariate model (GCM) used for Fig. 3."""
# data.py
import numpy as np
from tqdm import tqdm
class GaussianCovariateModel:
    def __init__(
        self,
        d,
        N,
        n,
        epochs,
        lam,
        gamma,
        F1_sq=1.0,
        tau_sq=0.0,
        Fstar_sq=0.0,
        activation=np.tanh,
        lr=1e-3,
        input_distribution="sphere",
        theta_distribution="sphere",
        nonlinear_fn=None,
        seed=None,
    ):
        self.d = d
        self.N = N
        self.n = n
        self.epochs = epochs
        self.gamma = gamma
        self.psi1 = N / d
        self.psi2 = n / d

        self.F1_sq = F1_sq
        self.tau_sq = tau_sq
        self.Fstar_sq = Fstar_sq
        self.lam = lam
        self.s2 = self.F1_sq + self.tau_sq + self.Fstar_sq

        self.activation = activation
        self.lr = lr

        self.input_distribution = input_distribution
        self.theta_distribution = theta_distribution
        self.nonlinear_fn = nonlinear_fn

        self.rng = np.random.default_rng(seed)

        # teacher vector beta with Var(<beta,x>/sqrt(d)) -> F1_sq
        self.beta = self._sample_beta()

        # fixed random features
        self.theta = self._sample_vectors(N, theta_distribution)
        self.G_theta = self.theta @ self.theta.T / self.d
        self.G_nl = None
        if self.Fstar_sq > 0 and self.nonlinear_fn is None:
            G = self.rng.normal(0.0, 1.0, size=(self.d, self.d))
            G = 0.5 * (G + G.T)
            G = G - np.trace(G) / self.d * np.eye(self.d)
            self.G_nl = G


        # trainable second-layer weights
        self.a = self.rng.normal(0.0, 1.0, size=(N, 1))
        self.a_init = self.a.copy()
        self.C0 = (self.a_init.T @ self.a_init / self.N).item()
        self.C0_theta = (self.a_init.T @(self.theta @ self.theta.T / self.d) @ self.a_init / self.N).item()
        

        # activation statistics
        self.mu0, self.mu1, self.mustar_sq = self._estimate_activation_moments()
        assert abs(self.mu0) < 5e-2, "Activation may not be centered: mu0 is not close to 0."
        self.s = self.mu1*self.theta @ self.beta / np.sqrt(self.d)
        self.kappa = (self.mu1**2 + self.mustar_sq)
        self.zeta = self.mu1**2 / self.mustar_sq if self.mustar_sq > 0 else np.inf

        # training data
        # training data
        self.X_train, self.y_train = self.generate_data(n)
        self.Phi_train = self.feature_matrix(self.X_train)

    def _sample_vectors(self, num, distribution):
        Z = self.rng.normal(0.0, 1.0, size=(num, self.d))

        if distribution == "gaussian":
            return Z

        if distribution == "sphere":
            norm = np.linalg.norm(Z, axis=1, keepdims=True)
            return np.sqrt(self.d) * Z / norm

        raise ValueError("distribution must be 'sphere' or 'gaussian'.")

    def _sample_beta(self):
        beta = self.rng.normal(0.0, 1.0, size=(self.d, 1))
        beta = beta / np.linalg.norm(beta)
        beta = beta * np.sqrt(self.d * self.F1_sq)
        return beta

    def _estimate_activation_moments(self, num_samples=200_000):
        G = self.rng.normal(0.0, 1.0, size=(num_samples,))
        sigma_G = self.activation(G)

        mu0 = np.mean(sigma_G)
        mu1 = np.mean(G * sigma_G)
        mustar_sq = np.mean(sigma_G**2) - mu0**2 - mu1**2

        return mu0, mu1, mustar_sq

    def generate_data(self, num_samples):
        X = self._sample_vectors(num_samples, self.input_distribution)

        signal = X @ self.beta / np.sqrt(self.d)

        if self.nonlinear_fn is not None:
            nonlinear = self.nonlinear_fn(X).reshape(num_samples, 1)

        elif self.Fstar_sq > 0:
            XG = X @ self.G_nl
            nonlinear_raw = np.sum((X @ self.G_nl) * X, axis=1, keepdims=True)
            nonlinear = np.sqrt(self.Fstar_sq) * nonlinear_raw / self.d

        else:
            nonlinear = np.zeros((num_samples, 1))

        noise = self.rng.normal(
            0.0,
            np.sqrt(self.tau_sq),
            size=(num_samples, 1),
        )

        y = signal + nonlinear + noise
        return X, y

    def feature_matrix(self, X):
        Z = X @ self.theta.T / np.sqrt(self.d)

        E = self.rng.normal(
            0.0,
            1.0,
            size=Z.shape,
        )

        Phi = self.mu1 * Z + np.sqrt(self.mustar_sq) * E
        return Phi

    def train_loss(self):
        y_hat = self.Phi_train @ self.a / np.sqrt(self.N)
        return np.mean((self.y_train - y_hat) ** 2)


    def train(self, num_test=10_000, early_stop=False, tol=1e-6):
        history = {
            "train_error": [],
            "test_error": [],
        }

        Phi = self.Phi_train
        previous_test_error = None
        X_test, y_test = self.generate_data(num_test)
        Phi_test = self.feature_matrix(X_test)

        for epoch in tqdm(range(self.epochs)):
            y_hat = Phi @ self.a / np.sqrt(self.N)
            residual = y_hat - self.y_train
            train_error = np.mean(residual**2)
            y_hat_test = Phi_test @ self.a / np.sqrt(self.N)
            test_error = np.mean((y_test - y_hat_test) ** 2)
        
            # if epoch%100==0 or epoch == self.epochs-1:
            #     print(f"Epoch {epoch:4d} | "
            #     f"Train: {train_error:.6f} | "
            #     f"Test: {test_error:.6f} | "
            #     f"Theory1: {theory_error1:.6f} | "
            #     f"Theory2: {theory_error2:.6f} | "
            #     f"Diff1: {abs(test_error-theory_error1):.6f} | "
            #     f"Diff2: {abs(test_error-theory_error2):.6f}"
            #     )


            history["train_error"].append(train_error)
            history["test_error"].append(test_error)
            grad_a = Phi.T @ residual / np.sqrt(self.N)+self.lam * self.a
            self.a -= self.lr * grad_a

            if early_stop and previous_test_error is not None:
                if abs(test_error - previous_test_error) < tol:
                    print(f"Early stop at epoch {epoch}")
                    break

            previous_test_error = test_error

        return history

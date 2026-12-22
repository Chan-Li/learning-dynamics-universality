"""Numerical solution of the DMFT equations of the random feature model.

All two-time functions are matrices on the grid t_i = i dt, one step per SGD update, with the
measure dt absorbed into the matrix elements, so that convolutions are matrix products.
With Hinv = H^{-1} and I the identity matrix, the equations are

    H        = I/dt + h_theta R_theta + h R
    R_theta  = R - a R_theta Hinv R
    dR/dt    = -(L + lam) R                      with R(t+dt, t) = 1
    L        = k0 Hinv - k1 Hinv R_theta Hinv
    m        = m_pref R_theta Hinv 1
    C_theta  = C - a (T C + C T^T) + a^2 T C T^T + a h_n R_theta D^T R_theta^T + q_m m m^T,
                                                      T = R_theta Hinv
    E        = w C + w_theta C_theta - g (m 1^T + 1 m^T) + s
    D        = Hinv E Hinv^T
    Sigma    = n0 D^T + n1 P D^T P^T + k1 P Hinv C Hinv^T P^T + n2 q q^T,
                                                      P = I - a Hinv R_theta,  q = Hinv (1 - b m)
    dC/dt    = -(L + lam) C + Sigma R^T

    generalization error = diag(E) - offset,     training error = diag(D)/dt^2

The physical and the reduced (corresponding-state) equations have this same form and differ only
in the coefficients. The reduced ones depend on the microscopic parameters only through psi1,
alpha = N/n, bet = mu_1^2/kappa, lambda* and sigma_y^2/epsilon_0.
"""
import numpy as np

TOL, MAX_ITER = 1e-10, 1000


class DMFT:
    def __init__(self, steps, dt, lam, C0, C_theta0, m0, coef):
        self.steps, self.dt, self.lam = steps, dt, lam
        self.C0, self.C_theta0, self.m0 = C0, C_theta0, m0
        self.__dict__.update(coef)

    @classmethod
    def physical(cls, model, steps):
        """Equations in the original variables, for the parameters of a RandomFeatureModel."""
        g, p1, p2, mu1sq, mussq = model.gamma, model.psi1, model.psi2, model.mu1**2, model.mustar_sq
        a = g * p2 * mu1sq
        return cls(steps, model.lr, model.lam, model.C_init, model.C_theta_init, model.m_init, dict(
            h=g * mussq, h_theta=g * mu1sq, h_n=g, a=a,
            k0=g * p2 * model.kappa / p1, k1=a**2 / p1,
            m_pref=a * model.F1_sq / np.sqrt(p1), q_m=p1 / (mu1sq * model.F1_sq), b=np.sqrt(p1) / model.F1_sq,
            w=mussq, w_theta=mu1sq, g=np.sqrt(p1), s=model.sigma_y_sq, offset=0.0,
            n0=g**2 * p2 * mussq / p1, n1=g**2 * p2 * mu1sq / p1, n2=(g * p2) ** 2 * mu1sq * model.F1_sq / p1))

    @classmethod
    def reduced(cls, model, steps):
        """Equations in the reduced variables; returns epsilon_g* and epsilon_tr*."""
        p1, alpha, bet = model.psi1, model.alpha, model.mu1**2 / model.kappa
        rate = model.gamma * model.kappa / alpha                       # t* = rate * t
        return cls(steps, rate * model.lr, model.lam / rate, model.C_init / model.C0_scale,
                   model.C_theta_init / model.C0_scale, model.m_init / model.m_scale, dict(
                       h=alpha * (1 - bet), h_theta=alpha * bet, h_n=alpha, a=p1 * bet, k0=1.0, k1=p1 * bet**2,
                       m_pref=1.0, q_m=p1, b=p1 * bet,
                       w=1 - bet, w_theta=bet, g=1.0, s=model.sigma_y_sq / model.error_scale,
                       offset=model.sigma_y_sq / model.error_scale,
                       n0=alpha * (1 - bet), n1=alpha * bet, n2=1.0))

    # ------------------------------------------------------------------------------------------

    def _update_R_theta(self):
        """Inner fixed point: R_theta and Hinv for the current R."""
        I = np.eye(self.steps)
        for _ in range(MAX_ITER):
            old = self.R_theta
            self.Hinv = np.linalg.inv(I / self.dt + self.h_theta * self.R_theta + self.h * self.R)
            self.R_theta = np.linalg.solve((I + self.a * self.Hinv @ self.R).T, self.R.T).T
            if np.sum((self.R_theta - old) ** 2) < TOL:
                break
        self.Hinv = np.linalg.inv(I / self.dt + self.h_theta * self.R_theta + self.h * self.R)
        self.L = self.k0 * self.Hinv - self.k1 * self.Hinv @ self.R_theta @ self.Hinv

    def _solve_response(self):
        self.R = np.diag(np.ones(self.steps - 1), -1)
        self.R_theta = np.zeros_like(self.R)
        for _ in range(MAX_ITER):
            old = self.R.copy()
            self._update_R_theta()
            drift = self.L @ self.R
            for i in range(self.steps - 1):
                self.R[i + 1] = (1 - self.lam * self.dt) * self.R[i] - drift[i]
                self.R[i + 1, i] += 1.0
            if np.sum((self.R - old) ** 2) < TOL:
                break
        self._update_R_theta()

    def _update_noise(self):
        """C_theta, the error kernels E and D, and the noise covariance Sigma for the current C."""
        one, m, a = np.ones((self.steps, 1)), self.m, self.a
        T = self.R_theta @ self.Hinv
        base = (self.C - a * (T @ self.C + self.C @ T.T) + a**2 * T @ self.C @ T.T + self.q_m * m @ m.T)
        for _ in range(MAX_ITER):
            old = self.C_theta
            self.E = (self.w * self.C + self.w_theta * self.C_theta - self.g * (m @ one.T + one @ m.T) + self.s)
            self.D = self.Hinv @ self.E @ self.Hinv.T
            self.C_theta = base + a * self.h_n * self.R_theta @ self.D.T @ self.R_theta.T
            self.C_theta[0, 0] = self.C_theta0
            if np.sum((self.C_theta - old) ** 2) < TOL:
                break
        P = np.eye(self.steps) - a * self.Hinv @ self.R_theta
        q = self.Hinv @ (one - self.b * m)
        PH = P @ self.Hinv
        self.Sigma = (self.n0 * self.D.T + self.n1 * P @ self.D.T @ P.T
                      + self.k1 * PH @ self.C @ PH.T + self.n2 * q @ q.T)

    def _solve_correlation(self):
        self.C = np.zeros((self.steps, self.steps))
        self.C[0, 0] = self.C0
        self.C_theta = np.zeros_like(self.C)
        self.C_theta[0, 0] = self.C_theta0
        diag = np.arange(self.steps - 1)
        for _ in range(MAX_ITER):
            old = self.C
            self._update_noise()
            dC = -self.L @ self.C - self.lam * self.dt * self.C + self.Sigma @ self.R.T
            new = np.zeros_like(self.C)
            new[0, 0] = self.C0
            new[1:] = np.tril(self.C[:-1] + dC[:-1])                           # C(t+dt, t') for t' <= t
            new[diag + 1, diag + 1] = self.C[diag, diag] + 2.0 * dC[diag, diag]
            self.C = np.tril(new) + np.tril(new, -1).T
            if np.sum((self.C - old) ** 2) < TOL:
                break
        self._update_noise()

    def solve(self):
        """Returns the generalization and training errors on the time grid, shape (steps,)."""
        self._solve_response()
        self.m = self.m_pref * np.sum(self.R_theta @ self.Hinv, axis=1, keepdims=True)
        self.m[0] = self.m0
        self._solve_correlation()
        return np.diag(self.E) - self.offset, np.diag(self.D) / self.dt**2

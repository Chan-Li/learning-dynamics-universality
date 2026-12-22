"""Random feature model (SGD simulation) and DMFT solver used for Fig. 2."""
# data.py
import numpy as np
from tqdm import tqdm
class RandomFeatureModel:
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
        self.X_train, self.y_train = self.generate_data(n)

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
        Phi = self.activation(Z)
        return Phi

    def predict(self, X):
        Phi = self.feature_matrix(X)
        y_hat = Phi @ self.a / np.sqrt(self.N)
        return y_hat

    def train_loss(self):
        y_hat = self.predict(self.X_train)
        return np.mean((self.y_train - y_hat) ** 2)


    def order_parameters(self):
        s = self.mu1*self.theta @ self.beta / np.sqrt(self.d)
        C = (self.a.T @ self.a / self.N).item()
        m = (self.a.T @ s / self.N).item()
        C1 = (self.a.T @ self.G_theta @ self.a / self.N).item()
        # linear_feature_var = (self.mu1**2 * (self.a.T @self.a / self.d).item())
        # nonlinear_feature_var = (self.mustar_sq * (self.a.T @ self.a / self.d).item())
        theory_error1 = self.s2 + self.mustar_sq * C+self.mu1**2*C1- 2.0* np.sqrt(self.psi1) * m
        theory_error2 = self.s2 + self.mustar_sq * C+self.mu1**2*C- 2.0* np.sqrt(self.psi1) * m
        return {
            "C": C,
            "C_theta": C1,
            "m": m,
            "theory_error1": theory_error1,
            "theory_error2": theory_error2,
        }

    def train(self, num_test=10_000, early_stop=False, tol=1e-6):
        history = {
            "train_error": [],
            "test_error": [],
            "C": [],
            "C_theta": [],
            "m": [],
            "theory_error1": [],
            "theory_error2": [],
        }

        Phi = self.feature_matrix(self.X_train)

        previous_test_error = None
        X_test, y_test = self.generate_data(num_test)

        for epoch in tqdm(range(self.epochs)):
            y_hat = Phi @ self.a / np.sqrt(self.N)
            residual = y_hat - self.y_train
            train_error = np.mean(residual**2)
            y_hat_test = self.predict(X_test)
            test_error = np.mean((y_test - y_hat_test) ** 2)
            obs = self.order_parameters()
            theory_error1 = obs["theory_error1"]
            theory_error2 = obs["theory_error2"]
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
            history["C"].append(obs["C"])
            history["C_theta"].append(obs["C_theta"])
            history["m"].append(obs["m"])
            history["theory_error1"].append(theory_error1)
            history["theory_error2"].append(theory_error2)
            mask = self.rng.binomial(n=1,p=self.gamma,size=(self.n, 1),)
            grad_a = Phi.T @ (mask * residual) / np.sqrt(self.N) + self.lam * self.a
            self.a -= self.lr * grad_a

            if early_stop and previous_test_error is not None:
                if abs(test_error - previous_test_error) < tol:
                    print(f"Early stop at epoch {epoch}")
                    break

            previous_test_error = test_error

        return history


def loop_sep(func, lim, var, dam, damp=False):
    x = []
    for i in tqdm(range(lim)):
        x=(var.copy())
        if damp:
            var = dam * x + (1 - dam) * func()
        else:
            var = func()

        if np.sum((var - x) ** 2) < 1e-10:
            # print("iteration stops at epoch", i)
            break
        if np.sum((var - x) ** 2)>1e+100:
            print("iteration diverged at epoch", i)
            break

    # print("The difference", np.sum((var - x) ** 2))

def symmetry(A):
    return np.tril(A) + np.tril(A, -1).T


def gen(N, sigma):
    testR = np.zeros((N, N))
    for j in range(N):
        for i in range(N):
            if i > j:
                testR[i, j] = np.random.normal(0, sigma)
    return testR


class RFM_DMFT_model(RandomFeatureModel):
    def __init__(self, *args,**kwargs):
        super().__init__(*args, **kwargs)

        self.dt = self.lr
        self.nTime = self.epochs

        self.T = self.nTime * self.dt

        # RFM-DMFT parameters
        
        # order parameters
        self.m0 = (self.a_init.T @ self.s / self.N).item()
        # response initial condition
        self.R = gen(self.nTime,0.1)*1
        self.R_theta = gen(self.nTime,0.0)*1
        self.m = np.zeros((self.nTime, 1))
        self.m[0] = self.m0

        self.C = np.zeros((self.nTime, self.nTime))
        self.C[0, 0] = self.C0
        self.C_theta = np.zeros((self.nTime, self.nTime))
        self.C_theta[0, 0] = self.C0_theta

        self.lim=1000
        self.invH = None
        self.invHT = None
        self.update_Hinverse()
        self.update_R_theta()

        self.damp = 0.99

        self.D = self.D_update()
        self.eg = self.generalization_error()

        self.et = np.zeros((self.nTime, 1))
        self.et[0] = self.eg[0]
        self.et =  self.errors()

    def update_Hinverse(self):
        self.invH = np.linalg.inv(self.gamma*(self.mu1**2 * self.R_theta+self.mustar_sq*self.R) + np.identity(self.nTime) / self.dt
        )
        self.invHT = self.invH.T
    def update_R_theta(self):
        a = self.gamma*self.psi2 * self.mu1**2
        I = np.eye(self.nTime)

        for it in range(self.lim):
            old = self.R_theta.copy()

            self.update_Hinverse()

            # Solve R_theta @ B = R
            B = I + a * (self.invH @ self.R)

            # Equivalent to B.T @ R_theta.T = R.T
            new_R_theta = np.linalg.solve(B.T, self.R.T).T

            self.R_theta = new_R_theta

            diff = np.sum((self.R_theta - old) ** 2)

            if diff < 1e-10:
                break

            if it > self.lim - 5 and diff > 1e-10:
                print("R_theta did not converge; final diff =", diff)

        return self.R_theta
    def response(self):
        self.update_R_theta()
        self.update_Hinverse()
        grad = (
            - self.gamma*self.kappa*self.psi2/self.psi1 * (self.invH @ self.R)
            +((self.gamma*self.gamma*self.psi2*self.psi2*self.mu1**4)/self.psi1)*self.invH@self.R_theta@self.invH@self.R)+ np.identity(self.nTime)

        for t1 in range(self.nTime - 1):
            for t2 in range(self.nTime):
                self.R[t1 + 1][t2] = self.R[t1][t2] + grad[t1, t2]-self.lam*self.R[t1][t2]*self.dt
        return self.R

    def m_update(self):
        self.update_R_theta()
        self.update_Hinverse()
        self.m = (self.gamma*self.psi2*(self.mu1**2)*self.F1_sq/np.sqrt(self.psi1))*np.sum(self.R_theta@self.invH,axis=1, keepdims=True)
        self.m[0] = self.m0
    def update_C_theta(self):
        """
        Fixed-point update for C_theta without explicit R^{-1}.
        """
        a = self.gamma * self.psi2 * self.mu1**2
        m = self.m.reshape(-1, 1)
        self.D_update()
        for it in range(self.lim):
            old = self.C_theta.copy()

            new_C_theta = (
                self.C
                - a * (self.R_theta @ self.invH @ self.C)
                - a * (self.C @ self.invHT @ self.R_theta.T)
                + a**2 * (self.R_theta @ self.invH @ self.C @ self.invHT @ self.R_theta.T)
                + self.gamma*a * (self.R_theta @ self.D.T @ self.R_theta.T)
                + self.psi1 / (self.mu1**2 * self.F1_sq) * (m @ m.T)
            )
            new_C_theta[0, 0] = self.C0_theta
            self.C_theta = new_C_theta

            diff = np.sum((self.C_theta - old) ** 2)
            if diff < 1e-10:
                break

            if it > self.lim - 5 and diff > 1e-10:
                print("C_theta did not converge; final diff =", diff)

        return self.C_theta 
    def D_update(self):
        """
        Compute D = H^{-1} C_eff (H^T)^{-1}.
        """
        self.update_Hinverse()
        self.update_R_theta()

        ones = np.ones((self.nTime, 1))
        # self.m_update()
        m = self.m.reshape(-1, 1)

        C_eff = (
            (self.mustar_sq * self.C + self.mu1**2 * self.C_theta)
            - np.sqrt(self.psi1) * (m @ ones.T)
            - np.sqrt(self.psi1) * (ones @ m.T)
            +  self.s2 * (ones @ ones.T)
        )

        self.D = self.invH @ C_eff @ self.invHT
        return self.D


    def noise_covariance(self):
        """
        Compute Delta without explicit R^{-1} or R_theta^{-1}.
        """
        # self.update_Hinverse()
        # self.update_R_theta()

        # If self.D is not already updated, update it here.
        self.D_update()

        ones = np.ones((self.nTime, 1))
        # self.m_update()
        m = self.m.reshape(-1, 1)

        I = np.eye(self.nTime)

        # P = I - a H^{-1} R_theta
        P = I - self.psi2*self.gamma*self.mu1*self.mu1 * (self.invH @ self.R_theta)

        # q = mu1^2 F1^2 psi2 H^{-1} 1 - a H^{-1} M_theta
        q = (
            (self.invH @ ones)-(np.sqrt(self.psi1)/self.F1_sq) * (self.invH @ m)
        )

        Delta = (
            (self.psi2 * self.mustar_sq * self.gamma*self.gamma/self.psi1)*self.D.T
            + (self.psi2 * self.mu1**2*self.gamma*self.gamma/self.psi1) * (P @ self.D.T @ P.T)
            + self.gamma*self.gamma * self.psi2**2 * self.mu1**4/self.psi1
            * (P @ self.invH @ self.C @ self.invHT @ P.T)
            + ((self.psi2*self.gamma*self.mu1)**2)*self.F1_sq/self.psi1 * (q @ q.T)
        )

        self.Delta = Delta
        return self.Delta

    def C_simp2(self, acc=False):
        self.update_Hinverse()
        self.C_theta = self.update_C_theta()
        self.Delta = self.noise_covariance()

        drift_kernel = (
        self.psi2 * self.kappa*self.gamma/self.psi1* self.invH
        - self.gamma*self.gamma * self.psi2**2 * self.mu1**4/self.psi1
        * (self.invH @ self.R_theta @ self.invH))

        gradC = (
            - drift_kernel @ self.C
            - self.lam * self.dt * self.C
            + self.Delta @ self.R.T
        )

        C_new = self.C.copy()

        for t1 in range(self.nTime - 1):
            for t2 in range(t1 + 1):
                C_new[t1 + 1, t2] = self.C[t1, t2] + gradC[t1, t2]
                C_new[t2, t1 + 1] = C_new[t1 + 1, t2]

            C_new[t1 + 1, t1 + 1] = self.C[t1, t1] + 2.0 * gradC[t1, t1]

        self.C = symmetry(C_new)
        return self.C
        

    def generalization_error(self):
        self.eg = (
            self.mustar_sq * np.diag(self.C).reshape(self.nTime, 1)
            +self.mu1**2*np.diag(self.C_theta).reshape(self.nTime, 1)
            - 2.0 * np.sqrt(self.psi1) * self.m.reshape(self.nTime, 1)
            + self.s2
        )
        return self.eg

    def errors(self):
        self.update_Hinverse()
        self.update_R_theta()
        self.m_update()
        self.update_C_theta()
        self.D_update()
        et_matrix = (1/(self.dt*self.dt)) * self.invH@((self.mustar_sq * self.C + self.mu1**2 * self.C_theta) - np.sqrt(self.psi1) * (self.m @ np.ones((1, self.nTime))) - np.sqrt(self.psi1) * (np.ones((self.nTime, 1)) @ self.m.T) +  self.s2 * (np.ones((self.nTime, 1)) @ np.ones((1, self.nTime))))@self.invHT
        return np.diag(et_matrix).reshape(self.nTime, 1)

    def loop(self, damp=False):
        loop_sep(self.response, 1000, self.R, self.damp, damp=damp)
        self.update_R_theta()
        self.m_update()
        loop_sep(self.C_simp2, 1000, self.C, self.damp, damp=damp)
        self.generalization_error()
        self.et = self.errors()
        # print("the generalization error is", self.eg[-1])
        # print("the training error is", self.errors())

        # print("self.F1_sq", self.F1_sq)
        # print("self.s2", self.s2)
        # print("self.mu1", self.mu1)
        # print("self.mustar_sq", self.mustar_sq)
        # print("self.psi1", self.psi1)
        # print("self.psi2", self.psi2)
        # print("self.kappa", self.kappa)

        # print("self.m final", self.m[-1])
        # print("self.C final", self.C[-1, -1])


import math
import torch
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
        activation=torch.tanh,
        lr=1e-3,
        input_distribution="sphere",
        theta_distribution="sphere",
        nonlinear_fn=None,
        seed=None,
        device=None,
        dtype=torch.float32,
    ):

        # =====================================================
        # Device and precision
        # =====================================================

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"

        self.device = torch.device(device)
        self.dtype = dtype

        # =====================================================
        # Dimensions
        # =====================================================

        self.d = d
        self.N = N
        self.n = n

        self.epochs = epochs

        self.psi1 = N / d
        self.psi2 = n / d

        # =====================================================
        # Dynamics
        # =====================================================

        self.gamma = gamma
        self.lr = lr
        self.lam = lam

        # =====================================================
        # Teacher parameters
        # =====================================================

        self.F1_sq = F1_sq
        self.tau_sq = tau_sq
        self.Fstar_sq = Fstar_sq

        self.s2 = (
            self.F1_sq
            + self.tau_sq
            + self.Fstar_sq
        )

        # =====================================================
        # Model definitions
        # =====================================================

        self.activation = activation

        self.input_distribution = input_distribution
        self.theta_distribution = theta_distribution

        self.nonlinear_fn = nonlinear_fn

        # =====================================================
        # Random generator
        # =====================================================

        self.seed = seed

        self.rng = torch.Generator(
            device=self.device
        )

        if seed is None:
            self.rng.seed()
        else:
            self.rng.manual_seed(int(seed))

        # =====================================================
        # Useful constants
        # =====================================================

        self.sqrt_d = math.sqrt(self.d)
        self.sqrt_N = math.sqrt(self.N)

        # =====================================================
        # Teacher vector beta
        # =====================================================

        self.beta = self._sample_beta()

        # =====================================================
        # Random feature directions
        # =====================================================

        self.theta = self._sample_vectors(
            self.N,
            self.theta_distribution,
        )

        # We intentionally do NOT construct
        #
        # G_theta = theta @ theta.T / d
        #
        # because G_theta is N x N.

        # =====================================================
        # Nonlinear teacher
        # =====================================================

        self.G_nl = None

        if (
            self.Fstar_sq > 0
            and self.nonlinear_fn is None
        ):

            G = torch.randn(
                self.d,
                self.d,
                generator=self.rng,
                device=self.device,
                dtype=self.dtype,
            )

            # Symmetrize
            G = 0.5 * (G + G.T)

            # Remove trace
            trace_per_dim = (
                torch.trace(G) / self.d
            )

            G.diagonal().sub_(
                trace_per_dim
            )

            self.G_nl = G

        # =====================================================
        # Trainable second-layer weights
        # =====================================================

        self.a = torch.randn(
            self.N,
            1,
            generator=self.rng,
            device=self.device,
            dtype=self.dtype,
        )

        self.a_init = self.a.clone()

        # C(0,0)
        self.C0 = (
            torch.sum(
                self.a_init * self.a_init
            )
            / self.N
        ).item()

        # C_theta(0,0)
        #
        # Original:
        #
        # a^T (theta theta^T / d) a / N
        #
        # Equivalent:
        #
        # ||theta^T a||^2 / (d N)

        thetaTa0 = (
            self.theta.T
            @ self.a_init
        )

        self.C0_theta = (
            torch.sum(
                thetaTa0 * thetaTa0
            )
            / (self.d * self.N)
        ).item()

        # =====================================================
        # Activation statistics
        # =====================================================

        (
            self.mu0,
            self.mu1,
            self.mustar_sq,
        ) = self._estimate_activation_moments()

        assert abs(self.mu0) < 5e-2, (
            "Activation may not be centered: "
            "mu0 is not close to 0."
        )

        # =====================================================
        # Teacher-feature overlap
        # =====================================================

        self.s = (
            self.mu1
            * (
                self.theta
                @ self.beta
            )
            / self.sqrt_d
        )

        self.kappa = (
            self.mu1**2
            + self.mustar_sq
        )

        if self.mustar_sq > 0:
            self.zeta = (
                self.mu1**2
                / self.mustar_sq
            )
        else:
            self.zeta = float("inf")

        # =====================================================
        # Training data
        # =====================================================

        (
            self.X_train,
            self.y_train,
        ) = self.generate_data(
            self.n
        )

    # =========================================================
    # Sample input/random-feature vectors
    # =========================================================

    def _sample_vectors(
        self,
        num,
        distribution,
    ):

        Z = torch.randn(
            num,
            self.d,
            generator=self.rng,
            device=self.device,
            dtype=self.dtype,
        )

        if distribution == "gaussian":
            return Z

        if distribution == "sphere":

            norm = torch.linalg.vector_norm(
                Z,
                dim=1,
                keepdim=True,
            )

            return (
                self.sqrt_d
                * Z
                / norm
            )

        raise ValueError(
            "distribution must be "
            "'sphere' or 'gaussian'."
        )

    # =========================================================
    # Teacher vector
    # =========================================================

    def _sample_beta(self):

        beta = torch.randn(
            self.d,
            1,
            generator=self.rng,
            device=self.device,
            dtype=self.dtype,
        )

        beta = (
            beta
            / torch.linalg.vector_norm(
                beta
            )
        )

        beta = (
            beta
            * math.sqrt(
                self.d
                * self.F1_sq
            )
        )

        return beta

    # =========================================================
    # Activation moments
    # =========================================================

    @torch.no_grad()
    def _estimate_activation_moments(
        self,
        num_samples=200_000,
    ):

        G = torch.randn(
            num_samples,
            generator=self.rng,
            device=self.device,
            dtype=self.dtype,
        )

        sigma_G = self.activation(G)

        mu0 = torch.mean(
            sigma_G
        )

        mu1 = torch.mean(
            G * sigma_G
        )

        mustar_sq = (
            torch.mean(
                sigma_G**2
            )
            - mu0**2
            - mu1**2
        )

        return (
            mu0.item(),
            mu1.item(),
            mustar_sq.item(),
        )

    # =========================================================
    # Generate data
    # =========================================================

    @torch.no_grad()
    def generate_data(
        self,
        num_samples,
    ):

        X = self._sample_vectors(
            num_samples,
            self.input_distribution,
        )

        # -----------------------------------------------------
        # Linear signal
        # -----------------------------------------------------

        signal = (
            X
            @ self.beta
            / self.sqrt_d
        )

        # -----------------------------------------------------
        # Nonlinear component
        # -----------------------------------------------------

        if self.nonlinear_fn is not None:

            nonlinear = (
                self.nonlinear_fn(X)
                .reshape(
                    num_samples,
                    1,
                )
            )

        elif self.Fstar_sq > 0:

            XG = (
                X
                @ self.G_nl
            )

            nonlinear_raw = torch.sum(
                XG * X,
                dim=1,
                keepdim=True,
            )

            nonlinear = (
                math.sqrt(
                    self.Fstar_sq
                )
                * nonlinear_raw
                / self.d
            )

            del XG

        else:

            nonlinear = torch.zeros(
                num_samples,
                1,
                device=self.device,
                dtype=self.dtype,
            )

        # -----------------------------------------------------
        # Label noise
        # -----------------------------------------------------

        noise = (
            math.sqrt(
                self.tau_sq
            )
            * torch.randn(
                num_samples,
                1,
                generator=self.rng,
                device=self.device,
                dtype=self.dtype,
            )
        )

        y = (
            signal
            + nonlinear
            + noise
        )

        return X, y

    # =========================================================
    # Random feature matrix
    # =========================================================

    @torch.no_grad()
    def feature_matrix(
        self,
        X,
    ):

        Z = (
            X
            @ self.theta.T
            / self.sqrt_d
        )

        return self.activation(Z)

    # =========================================================
    # Prediction
    # =========================================================

    @torch.no_grad()
    def predict(
        self,
        X,
    ):

        Phi = self.feature_matrix(X)

        return (
            Phi
            @ self.a
            / self.sqrt_N
        )

    # =========================================================
    # Train loss
    # =========================================================

    @torch.no_grad()
    def train_loss(self):

        y_hat = self.predict(
            self.X_train
        )

        return torch.mean(
            (
                self.y_train
                - y_hat
            )**2
        ).item()

    # =========================================================
    # Order parameters
    # =========================================================

    @torch.no_grad()
    def order_parameters(self):

        # -----------------------------------------------------
        # C
        # -----------------------------------------------------

        C = (
            torch.sum(
                self.a * self.a
            )
            / self.N
        ).item()

        # -----------------------------------------------------
        # m
        # -----------------------------------------------------

        m = (
            self.a.T
            @ self.s
            / self.N
        ).item()

        # -----------------------------------------------------
        # C_theta
        #
        # a^T theta theta^T a / (d N)
        # -----------------------------------------------------

        thetaTa = (
            self.theta.T
            @ self.a
        )

        C_theta = (
            torch.sum(
                thetaTa * thetaTa
            )
            / (
                self.d
                * self.N
            )
        ).item()

        # -----------------------------------------------------
        # Generalization error
        # -----------------------------------------------------

        theory_error1 = (
            self.s2
            + self.mustar_sq
            * C
            + self.mu1**2
            * C_theta
            - 2.0
            * math.sqrt(
                self.psi1
            )
            * m
        )

        theory_error2 = (
            self.s2
            + self.mustar_sq
            * C
            + self.mu1**2
            * C
            - 2.0
            * math.sqrt(
                self.psi1
            )
            * m
        )

        return {
            "C": C,
            "C_theta": C_theta,
            "m": m,
            "theory_error1": theory_error1,
            "theory_error2": theory_error2,
        }

    # =========================================================
    # Standard training interface
    # =========================================================

    @torch.no_grad()
    def train(
        self,
        num_test=10_000,
        early_stop=False,
        tol=1e-6,
        save_every=1,
        compute_test_error=True,
    ):

        history = {
            "epoch": [],
            "time": [],
            "train_error": [],
            "test_error": [],
            "C": [],
            "C_theta": [],
            "m": [],
            "theory_error1": [],
            "theory_error2": [],
        }

        Phi = self.feature_matrix(
            self.X_train
        )

        if compute_test_error:

            (
                X_test,
                y_test,
            ) = self.generate_data(
                num_test
            )

        else:

            X_test = None
            y_test = None

        previous_error = None

        for epoch in tqdm(
            range(self.epochs)
        ):

            # -------------------------------------------------
            # Prediction / residual
            # -------------------------------------------------

            y_hat = (
                Phi
                @ self.a
                / self.sqrt_N
            )

            residual = (
                y_hat
                - self.y_train
            )

            # -------------------------------------------------
            # Save
            # -------------------------------------------------

            if (
                epoch % save_every == 0
                or epoch
                == self.epochs - 1
            ):

                train_error = (
                    torch.mean(
                        residual**2
                    ).item()
                )

                obs = (
                    self.order_parameters()
                )

                if compute_test_error:

                    y_hat_test = (
                        self.predict(
                            X_test
                        )
                    )

                    test_error = (
                        torch.mean(
                            (
                                y_test
                                - y_hat_test
                            )**2
                        ).item()
                    )

                else:

                    test_error = float(
                        "nan"
                    )

                history[
                    "epoch"
                ].append(epoch)

                history[
                    "time"
                ].append(
                    epoch
                    * self.lr
                )

                history[
                    "train_error"
                ].append(
                    train_error
                )

                history[
                    "test_error"
                ].append(
                    test_error
                )

                history[
                    "C"
                ].append(
                    obs["C"]
                )

                history[
                    "C_theta"
                ].append(
                    obs["C_theta"]
                )

                history[
                    "m"
                ].append(
                    obs["m"]
                )

                history[
                    "theory_error1"
                ].append(
                    obs[
                        "theory_error1"
                    ]
                )

                history[
                    "theory_error2"
                ].append(
                    obs[
                        "theory_error2"
                    ]
                )

                current_error = (
                    test_error
                    if compute_test_error
                    else obs[
                        "theory_error1"
                    ]
                )

                if (
                    early_stop
                    and previous_error
                    is not None
                ):

                    if (
                        abs(
                            current_error
                            - previous_error
                        )
                        < tol
                    ):

                        print(
                            "Early stop at "
                            f"epoch {epoch}"
                        )

                        break

                previous_error = (
                    current_error
                )

            # -------------------------------------------------
            # Bernoulli SGD mask
            # -------------------------------------------------

            mask = (
                torch.rand(
                    self.n,
                    1,
                    generator=self.rng,
                    device=self.device,
                    dtype=self.dtype,
                )
                < self.gamma
            ).to(
                self.dtype
            )

            # -------------------------------------------------
            # Gradient
            # -------------------------------------------------

            grad_a = (
                Phi.T
                @ (
                    mask
                    * residual
                )
                / self.sqrt_N
                + self.lam
                * self.a
            )

            # -------------------------------------------------
            # Update
            # -------------------------------------------------

            self.a -= (
                self.lr
                * grad_a
            )

        return history
import collections
import time
from functools import partial

import scipy.sparse as sps

import jax
import jax.numpy as jnp

from pymanopt.tools import printer
from src.kmeans_utilities import symbasis, comms_invperm, coo_perm_col, orthogonal_hess

import warnings
warnings.filterwarnings("ignore", category=sps.linalg.MatrixRankWarning)


class KmeansTR():
    def __init__(
        self,
        max_iterations: int = 1000,
        min_gradient_norm: float = 1e-6,
        verbosity: int = 2,
        log_verbosity: int = 0
    ):
        self._max_iterations = max_iterations
        self._min_gradient_norm = min_gradient_norm
        self._verbosity = verbosity
        self._log_verbosity = log_verbosity
        self._log = None

    def run(
        self,
        data,
        rank,
        clusters,
        beta=0.1,
        kappa=(2.0, 1.5),
        mu=1.0,
        initial_point=None,
        maxinner=None
    ):
        # get Kmean parameters
        n, d = data.shape
        r = rank

        # store parameters for later use
        self._n = n
        self._n_root = n ** 0.5
        self._r = r
        self._d = d
        self._sqrtK1 = (clusters - 1) ** 0.5
        self._n_q_const = r * (r + 1) // 2
        self._n_const = int((d + 1) * (r - 1) + self._n_q_const + 1)

        # number of variables
        self.v_size = n * (r - 1)
        self.r_size = d * (r - 1)
        self.q_size = r * r

        # hyperparameters
        self._beta = beta
        self._kappa = kappa
        self._mu = mu

        # auxiliary matrices
        self._D = data.T
        row = jnp.arange(r - 1)
        col = row + 1
        self.E = sps.csr_array((jnp.ones(r - 1, dtype=jnp.int8), (row, col)),
                               shape=(r - 1, r))
        self.I_n = sps.eye_array(n)
        self.I_r = sps.eye_array(r)
        self.I_n_r1 = sps.eye_array(n * (r - 1))
        self.I_d_r1 = sps.eye_array(d * (r - 1))
        self.perm_n_r1 = comms_invperm(n, r - 1)
        self.perm_r_n = comms_invperm(r, n)
        self._symbasis = 2. * symbasis(self._r).T
        self.hOrth = orthogonal_hess(r)

        # Jacobian building blocks
        I_r1 = jnp.eye(r - 1)
        perm_r1_n = comms_invperm(r - 1, n)
        self.J1r = jnp.zeros((1, self.r_size))
        self.J2r = jnp.zeros((r - 1, self.r_size))
        self.J3r = -jnp.eye(self.r_size)
        self.J4r = jnp.zeros((self._n_q_const, self.r_size))
        self.J1q = jnp.zeros((1, self.q_size))
        self.J2q = jnp.zeros((r - 1, self.q_size))
        self.J3q = jnp.zeros((self.r_size, self.q_size))
        self.J2v = jnp.kron(I_r1, jnp.ones((1, n)))[:, perm_r1_n]
        self.J3v = jnp.kron(I_r1, self._D)[:, perm_r1_n]
        self.J4v = jnp.zeros((self._n_q_const, self.v_size))

        # create cost function
        self._cost = self._create_cost()

        if maxinner is None:
            maxinner = int(n // r)

        # V, Q, R variables
        X = initial_point
        R = self._D @ X[0]

        ## Initializations ##
        start_time = time.time()

        # Number of outer (TR) iterations. The semantic is that `iteration`
        # counts the number of iterations fully executed so far.
        iteration = 0

        # Initialize solution and companion measures: f(x)
        fX = self._cost(X[0], X[1])

        # ** Display:
        if self._verbosity == 1:
            print("Optimizing...")
        if self._verbosity >= 2:
            iteration_format_length = int(jnp.log10(self._max_iterations)) + 1
            column_printer = printer.ColumnPrinter(
                columns=[
                    ("Iteration", f"{iteration_format_length}d"),
                    ("Inner", "5d"),
                    ("beta", "9.2f"),
                    ("Cost", "+.6e"),
                    ("Gradient norm", ".6e"),
                ]
            )
        else:
            column_printer = printer.VoidPrinter()

        column_printer.print_header()

        self._initialize_log()
        beta_curr = self._beta
        while True:
            iteration += 1

            # **********************
            # ** Solve Subproblem **
            # **********************
            X_prop, fX_prop, norm_grad, beta, numit = self._lagrangian_sub_problem(
                X,
                R,
                beta_curr,
                self._kappa,
                fX,
                maxinner
            )

            beta_curr = beta

            # ** Display:
            column_printer.print_row([iteration, numit, beta, fX, norm_grad])

            self._add_log_entry(
                iteration=iteration,
                cost=fX,
                gradient_norm=norm_grad,
                num_inner=numit,
                beta=beta
            )

            # Check if the update had failed
            model_decreased = fX_prop < fX
            if not model_decreased:
                print("model did not decrease, stopped after "
                      f"{time.time() - start_time:.2f} seconds."
                      )
                return {
                    "time": time.time() - start_time,
                    "log": self._log,
                    "point": X_prop,
                    "cost": fX,
                    "gradient_norm": norm_grad,
                    "iterations": iteration
                }
            else:
                X = X_prop
                R = self._D @ X_prop[0]  # !!
                fX = fX_prop

            # ** CHECK STOPPING criteria
            run_time = time.time() - start_time
            stopping_criterion = None
            if iteration >= self._max_iterations:
                stopping_criterion = (
                    "Terminated - max iterations reached after "
                    f"{run_time:.2f} seconds."
                )
            elif norm_grad < self._min_gradient_norm:
                stopping_criterion = (
                    f"Terminated - min grad norm reached after {iteration} "
                    f"iterations, {run_time:.2f} seconds."
                )

            if stopping_criterion:
                if self._verbosity >= 1:
                    print(stopping_criterion)
                    print("")
                break

        opt_res = {
            "time": time.time() - start_time,
            "log": self._log,
            "point": X,
            "cost": fX,
            "gradient_norm": norm_grad,
            "iterations": iteration
        }
        return opt_res

    def _create_cost(self):
        @jax.jit
        def _cost(V, Q):
            U = V @ Q[1:, :] + Q[0, :] / (self._n ** 0.5)

            F1 = -((self._D @ V) ** 2.).sum()
            F2 = -self._mu * jnp.log(U).sum()

            return F1 + F2

        return _cost

    @partial(jax.jit, static_argnums=(0, ))
    def _retraction(self, X, U):
        # retract V
        V = X[0] + U[0]
        V = self._sqrtK1 * V / jnp.linalg.norm(V, 'fro')

        # retract Q
        # qr implementation from MANOPT
        Q = X[1] + U[1]
        q, r = jnp.linalg.qr(Q)

        # Compute signs or unit-modulus phase of entries of diagonal of r.
        s = jnp.diagonal(r).copy()
        s = jnp.where(s == 0, 1, s)
        s = s / jnp.abs(s)

        s = jnp.expand_dims(s, axis=-1)
        Q = q * s.T

        return (V, Q)

    @partial(jax.jit, static_argnums=(0, ))
    def _saddle_point_jacobian(self, V, Q):
        """
        Jacobian of the saddle point problem
        """
        Qhat = Q[1:, :]

        U = V @ Qhat + Q[0, :] / self._n_root
        U1 = jnp.power(U, -1)

        QU1 = self._mu * Q[1:, :] @ U1.T
        VU1 = self._mu * jnp.vstack((U1.sum(axis=0) / self._n_root, V.T @ U1))

        J1v = 2. * V.flatten()
        J4q = self._symbasis @ jnp.kron(jnp.eye(self._r), Q.T)

        U2 = jnp.power(U.ravel('F'), -2)

        return (QU1, VU1), (J1v, J4q), (U1, U2)

    def _saddle_point_hessian(self, V, Q, Aux):
        """
        Sparse Hessian of the saddle point problem
        """
        Qhat = Q[1:, :]
        Vhat = jnp.pad(V, ((0, 0), (1, 0)), constant_values=1. / self._n_root)

        U1, U2 = Aux
        dvU2 = sps.diags_array(U2.tolist(), offsets=0)

        QI = coo_perm_col(sps.kron(Qhat.T, self.I_n), self.perm_n_r1)
        IV = sps.kron(self.I_r, Vhat)

        hV = self._mu * (QI.T @ dvU2 @ QI)
        hQ = self._mu * (IV.T @ dvU2 @ IV)
        hQV = sps.kron(-U1, self.E) + (QI.T @ dvU2 @ IV)
        hQV *= self._mu

        return (hV, hQ, hQV)

    def _lagrangian_sub_problem(
        self, X, R, beta, kappa, fx_curr, maxinner
    ):

        # compute gradient/Jacobian
        g, J, Aux = self._saddle_point_jacobian(X[0], X[1])
        H = self._saddle_point_hessian(X[0], X[1], Aux)
        d = -jnp.concatenate((2. * R.flatten('F'),
                              g[0].flatten('F'),
                              g[1].flatten('F')))
        D = jnp.block([[self.J1r, J[0], self.J1q],
                       [self.J2r, self.J2v, self.J2q],
                       [self.J3r, self.J3v, self.J3q],
                       [self.J4r, self.J4v, J[1]]])

        # solve for the Lagrangian multipliers
        lam, norm_grad = jnp.linalg.lstsq(D.T, -d)[0:2]
        norm_grad = norm_grad.item() ** 0.5

        # compute linear coeff
        G = D.T.dot(lam) + d

        # compute cost Hessian
        hV, hQ, hQV = H

        # adding Hessian from constraints
        hOrth = sps.csr_array(jnp.einsum(
            'i, ijk->jk', lam[-self._n_q_const:], self.hOrth))
        hV = hV + lam[0] * 2. * self.I_n_r1
        hQ = hQ + hOrth

        H = sps.block_array([[-2 * self.I_d_r1, None, None],
                             [None, hV, hQV],
                             [None, hQV.T, hQ]], format='csc')
        H_diag = H.diagonal().copy()

        for j in range(int(maxinner)):
            H.setdiag(H_diag + beta)

            # solve QP
            try:
                S = sps.linalg.spsolve(H, D.T)
            except:
                beta *= kappa[1]
                continue

            y = sps.linalg.spsolve(H, G)
            y = -jnp.linalg.solve(D @ S, D @ y)
            x_prop = -sps.linalg.spsolve(H, G + D.T @ y)

            # retract solution proposal
            _, V_prop, Q_prop = self._reconstruct_mat(x_prop)
            V_prop, Q_prop = self._retraction(X, (V_prop, Q_prop))

            # check new solution
            fX_prop = self._cost(V_prop, Q_prop)
            if fX_prop > fx_curr or jnp.isnan(fX_prop):
                beta *= kappa[1]
            else:
                beta /= kappa[0]
                break

        X_prop = (V_prop, Q_prop)

        return X_prop, fX_prop, norm_grad, beta, j + 1

    @partial(jax.jit, static_argnums=(0, ))
    def _reconstruct_mat(self, x):
        r_size = self.r_size
        v_size = self.v_size
        q_size = self.q_size

        r_mat = x[0:r_size].reshape(self._d, self._r - 1, order='F')
        v_mat = x[r_size:(r_size + v_size)].reshape(self._n, self._r - 1)
        q_mat = x[(r_size + v_size):(r_size + v_size + q_size)
                  ].reshape(self._r, self._r, order='F')

        return r_mat, v_mat, q_mat

    def _initialize_log(self):
        self._log = {
            "optimizer": str(self),
            "stopping_criteria": {
                "max_iterations": self._max_iterations,
                "min_gradient_norm": self._min_gradient_norm
            },
            "iterations": collections.defaultdict(list)
            if self._log_verbosity >= 1
            else None,
        }

    def _add_log_entry(self, *, iteration, cost, **kwargs):
        if self._log_verbosity <= 0:
            return
        self._log["iterations"]["time"].append(time.time())
        self._log["iterations"]["iteration"].append(iteration)
        # self._log["iterations"]["point"].append(point)
        self._log["iterations"]["cost"].append(cost)
        for key, value in kwargs.items():
            self._log["iterations"][key].append(value)

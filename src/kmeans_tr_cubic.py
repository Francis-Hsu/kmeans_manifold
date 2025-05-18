import collections
import time

import scipy.sparse as sps

import jax
import jax.numpy as jnp

from pymanopt.tools import printer

from src.kmeans_utilities import svec, symbasis, comms_invperm, coo_perm_col, coo_perm_both

import warnings
warnings.filterwarnings("ignore", category=sps.linalg.MatrixRankWarning)


class KmeansTRCubic():
    def __init__(
        self,
        retraction,
        max_iterations: int = 1000,
        min_gradient_norm: float = 1e-6,
        verbosity: int = 2,
        log_verbosity: int = 0
    ):
        self._retraction = retraction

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
        sigma=1.0,
        gamma=(1.2, 10.),
        eta=(0.3, 0.6),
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
        self._K = clusters
        self._n_q_const = r * (r + 1) // 2
        self._n_const = int((d + 1) * (r - 1) + self._n_q_const + 1)

        # number of variables
        self.v_size = n * (r - 1)
        self.r_size = d * (r - 1)
        self.q_size = r * r

        self._beta = beta
        self._sigma = sigma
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

        # autodiff Hessian for the orthogonality constraint
        self._cost = self._create_cost()
        self._saddle_point_jacobian = jax.jit(
            jax.jacrev(self._saddle_point_cost))
        self._orthogonal_hess = self._set_orthogonal_hess()

        if maxinner is None:
            maxinner = n

        # V, Q, R variables
        X = initial_point
        R = self._D @ X[0]

        ## Initializations ##
        # compute the Hessian of the orthogonality constraint
        self.hOrth = self._orthogonal_hess(X[1].flatten('F'))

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
                    ("sigma", "9.2f"),
                    ("rho", "9.2f"),
                    ("Cost", "+.6e"),
                    ("Gradient norm", ".6e"),
                    ("Note               ", ""),
                ]
            )
        else:
            column_printer = printer.VoidPrinter()

        column_printer.print_header()

        self._initialize_log()
        note_msg = ''
        # beta_curr = self._beta
        while True:
            iteration += 1

            # *************************
            # ** Solve QP Subproblem **
            # *************************
            X_prop, fX_prop, norm_grad, m_curr, beta, numit = self._lagrangian_sub_problem(
                X,
                R,
                maxinner
            )
            if jnp.isnan(fX_prop):
                note_msg = "infeasible solution encountered"
                self._sigma *= gamma[1]
                continue

            # Check if the update failed
            rho_curr = (fX - fX_prop) / (m_curr)
            model_decreased = rho_curr > eta[0]
            if not model_decreased:
                note_msg = "unsuccessful iteration"
                if self._verbosity == 1:
                    print(note_msg)
                self._sigma *= gamma[1]
                if rho_curr < -100:
                    opt_res = {
                        "time": time.time() - start_time,
                        "log": self._log,
                        "point": X,
                        "cost": fX,
                        "gradient_norm": norm_grad,
                        "iterations": iteration
                    }
                    return opt_res
            else:
                X = X_prop
                R = self._D @ X_prop[0]  # !!
                fX = fX_prop
                self._sigma /= gamma[0]
                if rho_curr > eta[1]:
                    self._sigma /= gamma[0]

            # ** Display:
            column_printer.print_row([iteration, numit, beta,
                                      self._sigma, rho_curr,
                                      fX, norm_grad, note_msg])
            note_msg = ''

            self._add_log_entry(
                iteration=iteration,
                cost=fX,
                gradient_norm=norm_grad,
                num_inner=numit,
                beta=beta,
                sigma=self._sigma,
                rho=rho_curr
            )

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
            U = V @ Q[1:, :] + Q[0, :] / self._n_root

            F1 = -((self._D @ V) ** 2.).sum()
            F2 = -self._mu * jnp.log(U).sum()

            return F1 + F2

        return _cost

    @jax.jit
    def _saddle_point_cost(self, x):
        n = self._n
        r = self._r

        v_mat, r_mat, q_mat = self._reconstruct_mat(x)

        f1 = -jnp.linalg.norm(r_mat) ** 2.
        f2 = -self._mu * jnp.log(v_mat @ q_mat[1:, :] +
                                 q_mat[0, :] / (n ** 0.5)).sum()

        g1 = jnp.linalg.norm(v_mat)[None] ** 2. - (self._K - 1)
        g2 = v_mat.sum(0)
        g3 = (self._D @ v_mat - r_mat).flatten('F')
        g4 = svec((q_mat.T @ q_mat).at[jnp.diag_indices(r)].subtract(1))

        return f1 + f2, jnp.concatenate([g1, g2, g3, g4])

    def _saddle_point_jacobian_and_hess(self, V, Q):
        """
        Sparse Jacobian and Hessian of the saddle point problem
        """
        Qhat = Q[1:, :]
        Vhat = jnp.pad(V, ((0, 0), (1, 0)), constant_values=1. / self._n_root)

        U = V @ Qhat + Q[0, :] / self._n_root
        U1 = jnp.power(U, -1)
        dvU2 = sps.diags_array(jnp.power(U, -2).ravel('F').tolist(), offsets=0)

        QU1 = self._mu * Q[1:, :] @ U1.T
        VU1 = self._mu * jnp.vstack((U1.sum(axis=0) / self._n_root, V.T @ U1))

        J1v = 2. * V.flatten()
        J4q = self._symbasis @ jnp.kron(jnp.eye(self._r), Q.T)

        QI = sps.kron(Qhat, self.I_n)
        IV = sps.kron(self.I_r, Vhat)

        hV = self._mu * \
            coo_perm_both((QI @ dvU2 @ QI.T).tocoo(), self.perm_n_r1)

        hQ = self._mu * \
            sps.kron(self.I_r, Vhat.T) @ dvU2 @ sps.kron(self.I_r, Vhat)

        hQV = self._mu * sps.kron(-U1, self.E)
        hQV += self._mu * \
            coo_perm_col(sps.kron(self.I_n, Qhat, 'coo'),
                         self.perm_r_n) @ dvU2 @ IV

        return (QU1, VU1), (J1v, J4q), (hV, hQ, hQV)

    def _set_orthogonal_hess(self):
        """
        Hessian of the orthogonality constraint
        """
        def _orthogonal_grad(q):
            q_mat = q.reshape(self._r, self._r).T

            return self._symbasis @ jnp.kron(jnp.eye(self._r), q_mat.T)

        return jax.jacrev(_orthogonal_grad)

    def _lagrangian_sub_problem(
        self, X, R, maxinner
    ):
        # compute gradient/Jacobian
        g, J, H = self._saddle_point_jacobian_and_hess(X[0], X[1])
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

        lb = 1
        ub = self._sigma

        H.setdiag(H_diag + lb)
        x_prop = -sps.linalg.spsolve(H, G)
        x_norm = jnp.linalg.norm(x_prop)
        f_l = lb - x_norm * self._sigma

        for j in range(int(maxinner)):
            beta = (lb + ub) / 2

            # S = S0.copy()
            H.setdiag(H_diag + beta)

            try:
                S = sps.linalg.spsolve(H, D.T)
            except:
                lb = beta
                f_l = f_m
                continue

            S = D @ S
            y = D @ sps.linalg.spsolve(H, G)
            y = -jnp.linalg.solve(S, y)
            x_prop = -sps.linalg.spsolve(H, G + D.T @ y)
            x_norm = jnp.linalg.norm(x_prop)

            f_m = beta - x_norm * self._sigma

            if f_m * f_l < 0:
                ub = beta
            else:
                lb = beta
                f_l = f_m

        beta = (lb + ub) / 2
        H.setdiag(H_diag + beta)
        S = D @ sps.linalg.spsolve(H, D.T)
        y = D @ sps.linalg.spsolve(H, G)
        y = -jnp.linalg.solve(S, y)
        x_prop = -sps.linalg.spsolve(H, G + D.T @ y)
        x_norm = jnp.linalg.norm(x_prop)

        m_k = self._sigma * (x_norm ** 3.) / 3.
        m_k += x_prop.dot(H @ x_prop) / 2.
        m_k -= G.dot(x_prop)

        # retract solution proposal
        _, V_prop, Q_prop = self._reconstruct_mat(x_prop)
        V_prop, Q_prop = self._retraction(X, (V_prop, Q_prop))

        # check feasibility
        U_prop = V_prop @ Q_prop[1:, :] + Q_prop[0, :] / (self._n ** 0.5)

        if U_prop.min() < 1e-5:
            fX_prop = jnp.nan
        else:
            fX_prop = self._cost(V_prop, Q_prop)
        X_prop = (V_prop, Q_prop)

        return X_prop, fX_prop, norm_grad, m_k, beta, j + 1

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

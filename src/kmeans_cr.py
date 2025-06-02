import collections
import time

import numpy as np
import scipy.sparse as sps

from src.kmeans_printer import ColumnPrinter, VoidPrinter
from src.kmeans_utilities import symbasis, comms_invperm, coo_perm_col

import warnings
warnings.filterwarnings("ignore", category=sps.linalg.MatrixRankWarning)


def orthogonal_hess(r):
    """
    Compute Hessian of the orthogonality constraint
    """
    I = np.eye(r)
    sqrt2 = 2 ** 0.5

    row_idx = []
    col_idx = []
    svec_factor = []
    for i in range(r):
        for j in range(i, r):
            row_idx.append(i)
            col_idx.append(j)

            if i == j:
                svec_factor.append(1)
            else:
                svec_factor.append(sqrt2)

    EE = np.einsum('ij, ik->ijk', I[row_idx, :], I[:, col_idx].T)
    EE *= np.array(svec_factor)[:, None, None]

    return np.kron(EE, I) + np.kron(EE.transpose(0, 2, 1), I)


class KmeansCR():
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
        row = np.arange(r - 1)
        col = row + 1
        self.E = sps.csr_array((np.ones(r - 1, dtype=np.int8), (row, col)),
                               shape=(r - 1, r))
        self.I_n = sps.eye_array(n)
        self.I_r = sps.eye_array(r)
        self.I_n_r1 = sps.eye_array(n * (r - 1))
        self.I_d_r1 = sps.eye_array(d * (r - 1))
        self.perm_n_r1 = comms_invperm(n, r - 1)
        self._symbasis = 2. * symbasis(self._r).T
        self.hOrth = orthogonal_hess(r)
        self.XI = (2. ** .5) * np.kron(data, np.eye(r - 1))

        # Jacobian building blocks
        I_r1 = np.eye(r - 1)
        perm_r1_n = comms_invperm(r - 1, n)
        self.J1q = np.zeros((1, self.q_size))
        self.J2q = np.zeros((r - 1, self.q_size))
        self.J2v = np.kron(I_r1, np.ones((1, n)))[:, perm_r1_n]
        self.J3v = np.zeros((self._n_q_const, self.v_size))

        # create cost function
        self._cost = self._create_cost()

        if maxinner is None:
            maxinner = int(n // r)

        # V, Q, R variables
        X = initial_point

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
            iteration_format_length = int(np.log10(self._max_iterations)) + 1
            column_printer = ColumnPrinter(
                columns=[
                    ("Iteration", f"{iteration_format_length}d"),
                    ("Inner", "5d"),
                    ("beta", "9.2f"),
                    ("Cost", "+.6e"),
                    ("Gradient norm", ".6e"),
                ]
            )
        else:
            column_printer = VoidPrinter()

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
        def _cost(V, Q):
            U = V @ Q[1:, :] + Q[0, :] / (self._n ** 0.5)

            F1 = -(self._D.dot(V) ** 2.).sum()
            with np.errstate(invalid='ignore'):
                F2 = -self._mu * np.log(U).sum()

            return F1 + F2

        return _cost

    def _retraction(self, X, U):
        # retract V
        V = X[0] + U[0]
        V = self._sqrtK1 * V / np.linalg.norm(V, 'fro')

        # retract Q
        # qr implementation from MANOPT
        Q = X[1] + U[1]
        q, r = np.linalg.qr(Q)

        # Compute signs or unit-modulus phase of entries of diagonal of r.
        s = np.diagonal(r).copy()
        s = np.where(s == 0, 1, s)
        s = s / np.abs(s)

        s = np.expand_dims(s, axis=-1)
        Q = q * s.T

        return (V, Q)

    def _saddle_point_jacobian(self, V, Q):
        """
        Jacobian of the saddle point problem
        """
        Qhat = Q[1:, :]

        U = V @ Qhat + Q[0, :] / self._n_root
        U1 = np.power(U, -1)
        U2 = np.power(U.ravel('F'), -2)

        QU1 = self._mu * (Q[1:, :] @ U1.T).flatten('F')
        QU1 += 2. * (self._D.T @ self._D.dot(V)).flatten()
        VU1 = (np.vstack((U1.sum(axis=0) / self._n_root, V.T @ U1))).flatten('F')
        VU1 *= self._mu

        J1v = 2. * V.flatten()
        J3q = self._symbasis @ np.kron(np.eye(self._r), Q.T)

        return (QU1, VU1), (J1v, J3q), (U1, U2)

    def _saddle_point_hessian(self, V, Q, Aux):
        """
        Sparse Hessian of the saddle point problem
        """
        Qhat = Q[1:, :]
        Vhat = np.pad(V, ((0, 0), (1, 0)), constant_values=1. / self._n_root)

        U1, U2 = Aux
        dvU2 = sps.diags_array(U2.tolist(), offsets=0)

        QI = coo_perm_col(sps.kron(Qhat.T, self.I_n), self.perm_n_r1)
        IV = sps.kron(self.I_r, Vhat)

        hV = self._mu * (QI.T @ dvU2 @ QI)
        hQ = self._mu * (IV.T @ dvU2 @ IV)
        hVQ = sps.kron(-U1, self.E) + (QI.T @ dvU2 @ IV)
        hVQ *= self._mu

        return (hV.tocsc(), hQ.tocsc(), hVQ.todense())

    def _lagrangian_sub_problem(self, X, beta, kappa, fx_curr, maxinner):
        # compute gradient/Jacobian/Hessian
        g, Jacob, Aux = self._saddle_point_jacobian(X[0], X[1])
        hV, hQ, hVQ = self._saddle_point_hessian(X[0], X[1], Aux)
        d = np.concatenate((g[0], g[1]))
        J = np.block([[Jacob[0], self.J1q],
                      [self.J2v, self.J2q],
                      [self.J3v, Jacob[1]]]).T

        # solve for the Lagrangian multipliers
        lam, norm_grad = np.linalg.lstsq(J, d)[0:2]
        norm_grad = norm_grad.item() ** 0.5

        # compute linear coefficients
        G = J.dot(lam) - d

        # adding Hessian from constraints
        hOrth = np.einsum('i, ijk->jk', lam[-self._n_q_const:], self.hOrth)
        hV += lam[0] * 2. * self.I_n_r1
        hQ += sps.csr_array(hOrth)

        # matrix blocks
        Gv = -G[:self.v_size]
        Gq = -G[self.v_size:(self.v_size + self.q_size)]
        Jv = J[:self.v_size]
        Jq = J[self.v_size:(self.v_size + self.q_size)]
        K12 = np.block([hVQ, Jv, self.XI])

        # save diagonal elements
        hV_diag = hV.diagonal().copy()
        hQ_diag = hQ.diagonal().copy()

        B = np.pad(Gq, (0, self._n_const))
        for j in range(int(maxinner)):
            # cubic regularization
            hV.setdiag(hV_diag + beta)
            hQ.setdiag(hQ_diag + beta)

            # Schur complement
            K22 = sps.block_array([[hQ, Jq, None],
                                   [Jq.T, None, None],
                                   [None, None, self.I_d_r1]]).todense()
            S = K22 - K12.T @ sps.linalg.spsolve(hV, K12)

            # solve for proposals
            Q_prop = np.linalg.solve(S, B - K12.T @ sps.linalg.spsolve(hV, Gv))
            V_prop = sps.linalg.spsolve(hV, Gv - K12 @ Q_prop)

            # retract solution proposal
            V_prop, Q_prop = self._reconstruct_mat(
                V_prop, Q_prop[:self.q_size])
            V_prop, Q_prop = self._retraction(X, (V_prop, Q_prop))

            # check new solution
            fX_prop = self._cost(V_prop, Q_prop)
            if fX_prop > fx_curr or np.isnan(fX_prop):
                beta *= kappa[1]
            else:
                beta /= kappa[0]
                break

        return (V_prop, Q_prop), fX_prop, norm_grad, beta, j + 1

    def _reconstruct_mat(self, v, q):
        v_mat = v.reshape(self._n, self._r - 1)
        q_mat = q.reshape(self._r, self._r, order='F')

        return v_mat, q_mat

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
        self._log["iterations"]["cost"].append(cost)
        for key, value in kwargs.items():
            self._log["iterations"][key].append(value)

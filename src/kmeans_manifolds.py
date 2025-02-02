import jax.random as random
import jax.numpy as jnp
from jax.scipy.linalg import expm

from pymanopt.manifolds.manifold import Manifold
from pymanopt.tools.multi import multiqr


class ZeroSumSphere(Manifold):
    def __init__(self, n, r, K):
        self._n = n
        self._r = r
        self._R = K - 1
        self.key = random.key(n * r + K)

        if r < K:
            raise ValueError(
                f"Need r >= K. Value supplied was r = {r} and K = {K}")

        name = f"Zero sum sphere manifold ZSS({n},{r},{K})"
        dimension = n * r - r - 1
        super().__init__(name, dimension)

    def inner_product(self, X, U, V):
        return jnp.einsum('ij, ij->', U, V)

    def norm(self, X, U):
        return jnp.linalg.norm(U, 'fro')

    def projection(self, X, U):
        P1 = U - U.sum(axis=0) / self._n
        P2 = (jnp.einsum('ij, ij->', U, X) / self._R) * X

        return P1 - P2

    def random_point(self):
        self.key, subkey = random.split(self.key)
        V = random.normal(subkey, shape=(self._n, self._r))
        V = V - V.sum(axis=0) / self._n
        c = (self._R ** 0.5) / jnp.linalg.norm(V, 'fro')

        return c * V

    def random_tangent_vector(self, X):
        self.key, subkey = random.split(self.key)
        V = self.projection(X, random.normal(
            subkey, shape=(self._n, self._r)))

        return V / jnp.linalg.norm(V, 'fro')

    to_tangent_space = projection

    def euclidean_to_riemannian_gradient(self, X, G):
        return self.projection(X, G)

    def euclidean_to_riemannian_hessian(self, X, G, H, U):
        P = jnp.einsum('ij, ij->', G, X)

        return self.projection(X, H - P * U / self._R)

    def retraction(self, X, U):
        S = X + U

        return (self._R ** 0.5) * S / jnp.linalg.norm(S, 'fro')

    def zero_vector(self, X):
        return jnp.zeros_like(X)


class StiefelOne(Manifold):
    def __init__(self, n, k):
        self._n = n
        self._k = k
        self.key = random.key(n * k)

        name = f"Stiefel manifold ({n},{k}) with columns spanning 1."
        dimension = n * k
        super().__init__(name, dimension)

    def inner_product(self, Y, U, V):
        return jnp.einsum('ij, ij->', U, V)

    def norm(self, Y, U):
        return jnp.linalg.norm(U, 'fro')

    def projection(self, Y, W):
        x = (W @ Y.T).mean(1)
        Xout = jnp.add.outer(x, x)
        Omega = (W.T @ Y + Y.T @ W - 2. * Y.T @ Xout @ Y) / 4.

        return W - 2. * Y @ Omega - Xout @ Y

    def random_point(self):
        self.key, subkey = random.split(self.key)
        H = random.normal(subkey, shape=(self._n, self._k - 1))
        H = jnp.pad(H, ((0, 0), (1, 0)), constant_values=1)
        Y, _ = multiqr(H)

        return Y

    def random_tangent_vector(self, X):
        self.key, subkey = random.split(self.key)
        V = self.projection(X, random.normal(
            subkey, shape=(self._n, self._k)))

        return V / jnp.linalg.norm(V, 'fro')

    to_tangent_space = projection

    def euclidean_to_riemannian_gradient(self, X, G):
        return self.projection(X, G)

    def retraction(self, Y, V):
        S = V @ Y.T
        A = Y @ Y.T @ S
        B = S - S.T - 2. * A

        return expm(B, max_squarings=32) @ expm(A, max_squarings=32) @ Y

    def zero_vector(self, X):
        return jnp.zeros_like(X)

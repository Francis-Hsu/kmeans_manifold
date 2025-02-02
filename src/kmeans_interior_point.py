import jax
import jax.numpy as jnp


def interior_point_repeat(n, K, r):
    m = n / r
    assert m % 1 == 0, "r does not divide n"
    m = int(m)

    b = 1. / r - (K - 1) ** 0.5 / (r * (r - 1) ** 0.5)
    a = 1. - (r - 1) * b

    U0 = (a - b) * jnp.eye(r) + jnp.full((r, r), b)
    U0 = jnp.repeat(U0, m, axis=0) / (m ** 0.5)

    P, S, Q0 = jnp.linalg.svd(U0, full_matrices=False)
    if P[0, 0] < 0:
        P = -P
        Q0 = -Q0
    V0 = P[:, 1:] @ jnp.diag(S[1:])

    return V0, Q0


def interior_point_rotate(key, n, K, r):
    # Cycle through points on the standard basis
    U0 = jnp.zeros((n, r))
    U0 = U0.at[[z for z in range(n)], [z % r for z in range(n)]].set(1)

    # Construct rotation to put the standard simplical cone from its axis
    # at [1,1,...,1] to [1,0,...,0]
    Q0 = jnp.hstack((jnp.ones(shape=(r, 1)),
                     jax.random.normal(key, shape=(r, r - 1))))
    Q0, _ = jnp.linalg.qr(Q0)
    Q0 = Q0 * jnp.sign(Q0[0, 0])

    # Shrink the other components towards the axis
    V0 = U0.dot(Q0) / jnp.sqrt(n / r)
    V0 = V0.at[:, 1:].subtract(V0[:, 1:].mean(axis=0))
    V0 = V0.at[:, 1:].divide(jnp.linalg.norm(V0[:, 1:], 'fro'))
    V0 = V0.at[:, 1:].multiply(jnp.sqrt(K - 1))

    # Rotate back
    # U0 = V0.dot(Q0.T)
    V0 = V0[:, 1:]
    Q0 = Q0.T

    return V0, Q0

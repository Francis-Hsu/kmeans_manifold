import math
import jax
import jax.numpy as jnp


def gmm_threshold(key, n, d, K, gamma, sigma=1.0) -> jnp.ndarray:
    """Generate samples from GMM."""
    log_n = math.log(n)
    Theta = 1 + math.sqrt(1 + K * d / (n * log_n))
    Theta *= 4. * log_n * sigma ** 2.
    Theta_min = gamma * Theta

    center = math.sqrt(Theta_min / 2) * jnp.eye(d)[:K]
    label = jax.random.randint(key, n, 0, K)
    X = sigma * jax.random.normal(key, (n, d)) + center[label]

    return X, label

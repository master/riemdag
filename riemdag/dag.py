"""Permutation-parameterized linear SEM loss and graph recovery."""

import jax
import jax.numpy as jnp
from jax import lax
from scipy.optimize import linear_sum_assignment

from riemdag.manifold import sinkhorn


def weights(p, l):
    """Return the weighted adjacency P tril(L) P^T."""
    return p @ jnp.tril(l, -1) @ p.T


def loss(params, x, lam):
    """Return the least-squares SEM loss with an L1 penalty on tril(L)."""
    p, l = params
    residual = x - x @ weights(p, l)
    return (
        jnp.sum(residual**2) / (2 * x.shape[0]) + lam * jnp.abs(jnp.tril(l, -1)).sum()
    )


def sinkhorn_params_loss(params, x, lam, tau, num_iter, key=None):
    """Evaluate loss at Sinkhorn(theta / tau) w/ Gumbel perturbation."""
    theta, l = params
    if key is not None:
        theta = theta + jax.random.gumbel(key, theta.shape, theta.dtype)
    return loss((sinkhorn(theta / tau, num_iter), l), x, lam)


def project_birkhoff(p0, num_iter):
    """Euclidean-project p0 onto the Birkhoff polytope by dual ascent."""
    d = p0.shape[0]

    def ascent(carry, _):
        """Update the row and column dual variables once."""
        u, v = carry
        slack = jnp.maximum(u[:, None] + v[None, :] - p0, 0)
        u = ((p0 - v[None, :] + slack).sum(1) - 1) / d
        slack = jnp.maximum(u[:, None] + v[None, :] - p0, 0)
        v = ((p0 - u[:, None] + slack).sum(0) - 1) / d
        return (u, v), None

    zeros = jnp.zeros(d, p0.dtype)
    (u, v), _ = lax.scan(ascent, (zeros, zeros), None, length=num_iter)
    return jnp.maximum(p0 - u[:, None] - v[None, :], 0)


def projected_gradient_step(p, grad, eta, alpha, num_iter):
    """Move p a fraction alpha toward the projection of p - eta * grad."""
    return p + alpha * (project_birkhoff(p - eta * grad, num_iter) - p)


def round_permutation(p):
    """Return the permutation matrix nearest to p by linear assignment."""
    rows, cols = linear_sum_assignment(-p)
    return jnp.zeros_like(p).at[rows, cols].set(1)


def adjacency(p, l, threshold):
    """Threshold the absolute weights into a boolean adjacency."""
    return jnp.abs(weights(p, l)) >= threshold

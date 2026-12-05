"""Permutation-parameterized linear SEM loss and graph recovery."""

import jax
import jax.numpy as jnp
from jax import lax
from scipy.optimize import linear_sum_assignment

from riemdag.manifold import sinkhorn


def weights(p, l):
    """Return the weighted adjacency P tril(L) P^T."""
    return p @ jnp.tril(l, -1) @ p.T


def penalty_w(w, lam, eps):
    """Return lam * sum(sqrt(w^2 + eps^2) - eps) over every entry of w."""
    smooth = jnp.sqrt(w**2 + eps**2) - eps if eps else jnp.abs(w)
    return lam * smooth.sum()


def penalty(l, lam, eps):
    """Return penalty_w of the strictly lower part of l."""
    return penalty_w(jnp.tril(l, -1), lam, eps)


def loss(params, x, lam, eps=0.0):
    """Return the least-squares SEM loss with a penalty of weight lam on tril(L)."""
    p, l = params
    residual = x - x @ weights(p, l)
    return jnp.sum(residual**2) / (2 * x.shape[0]) + penalty(l, lam, eps)


def notears_loss(params, x, lam, eps=0.0):
    """Return NOTEARS's squared loss with a penalty of weight lam on W."""
    p, l = params
    w = weights(p, l)
    return jnp.sum((x - x @ w) ** 2) / (2 * x.shape[0]) + penalty_w(w, lam, eps)


def golem_loss(params, x, lam, eps=0.0):
    """Return GOLEM-EV's negative log-likelihood with a penalty of weight lam on W."""
    p, l = params
    w = weights(p, l)
    fit = 0.5 * x.shape[1] * jnp.log(jnp.sum((x - x @ w) ** 2))
    logdet = jnp.linalg.slogdet(jnp.eye(w.shape[0]) - w)[1]
    return fit - logdet + penalty_w(w, lam, eps)


def golem_nv_loss(params, x, lam, eps=0.0):
    """Return GOLEM-NV's negative log-likelihood with a penalty of weight lam on W."""
    p, l = params
    w = weights(p, l)
    fit = 0.5 * jnp.sum(jnp.log(jnp.sum((x - x @ w) ** 2, axis=0)))
    logdet = jnp.linalg.slogdet(jnp.eye(w.shape[0]) - w)[1]
    return fit - logdet + penalty_w(w, lam, eps)


def sinkhorn_params_loss(
    params, x, lam, tau, num_iter, key=None, eps=0.0, objective=loss
):
    """Evaluate objective at Sinkhorn(theta / tau) w/ Gumbel perturbation."""
    theta, l = params
    if key is not None:
        theta = theta + jax.random.gumbel(key, theta.shape, theta.dtype)
    return objective((sinkhorn(theta / tau, num_iter), l), x, lam, eps)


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

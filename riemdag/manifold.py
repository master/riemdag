"""Doubly stochastic, Euclidean, and product manifolds."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax


class Manifold(NamedTuple):
    """Riemannian manifold base class."""

    inner: Callable
    proj: Callable
    rgrad: Callable
    retr: Callable
    random: Callable
    christoffel: Callable


def sinkhorn(log_alpha, num_iter):
    """Balance exp(log_alpha) to a doubly stochastic matrix by Sinkhorn."""

    def normalize(log_p, _):
        log_p = log_p - jax.nn.logsumexp(log_p, axis=-1, keepdims=True)
        log_p = log_p - jax.nn.logsumexp(log_p, axis=-2, keepdims=True)
        return log_p, None

    return jnp.exp(lax.scan(normalize, log_alpha, None, length=num_iter)[0])


def doubly_stochastic(num_iter):
    """Birkhoff polytope with the Fisher metric."""

    def proj(x, u):
        """Fisher-orthogonally project u onto the tangent space at x."""
        eye = jnp.eye(x.shape[0], dtype=x.dtype)
        shifted = eye - x @ x.T + 1 / x.shape[0]
        alpha = jnp.linalg.solve(shifted, u.sum(1) - x @ u.sum(0))
        beta = u.sum(0) - x.T @ alpha
        return u - (alpha[:, None] + beta[None, :]) * x

    return Manifold(
        inner=lambda x, u, v: jnp.sum(u * v / x),
        proj=proj,
        rgrad=lambda x, g: proj(x, g * x),
        retr=lambda x, v: sinkhorn(jnp.log(x) + v / x, num_iter),
        random=lambda key, d: sinkhorn(jax.random.normal(key, (d, d)), num_iter),
        christoffel=lambda x, u, v: -0.5 * u * v / x,
    )


def euclidean():
    """Flat d-by-d matrices manifold."""
    return Manifold(
        inner=lambda x, u, v: jnp.sum(u * v),
        proj=lambda x, u: u,
        rgrad=lambda x, g: g,
        retr=lambda x, v: x + v,
        random=lambda key, d: jax.random.normal(key, (d, d)),
        christoffel=lambda x, u, v: jnp.zeros_like(u),
    )


def product(*manifolds):
    """Product manifold."""

    def componentwise(name):
        return lambda *args: tuple(
            getattr(m, name)(*a) for m, a in zip(manifolds, zip(*args))
        )

    return Manifold(
        inner=lambda x, u, v: sum(m.inner(*a) for m, a in zip(manifolds, zip(x, u, v))),
        proj=componentwise("proj"),
        rgrad=componentwise("rgrad"),
        retr=componentwise("retr"),
        random=lambda key, d: tuple(
            m.random(k, d)
            for m, k in zip(manifolds, jax.random.split(key, len(manifolds)))
        ),
        christoffel=componentwise("christoffel"),
    )

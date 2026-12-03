"""Riemannian first- and second-order optimizers."""

import jax
import jax.numpy as jnp
import optax
import optax.tree_utils as otu
from jax import lax


def _linearize_rgrad(m, f, x):
    """Return the Riemannian gradient of f at x and its Hessian operator."""
    g, dg = jax.linearize(lambda x: m.rgrad(x, jax.grad(f)(x)), x)
    return g, lambda v: m.proj(x, jax.tree.map(jnp.add, dg(v), m.christoffel(x, g, v)))


def rhvp(m, f, x, v):
    """Apply the Riemannian Hessian of f at x to the tangent vector v."""
    return _linearize_rgrad(m, f, x)[1](v)


def rsgd(m, lr):
    """Riemannian gradient descent."""

    def update(grads, state, params):
        step = otu.tree_scale(-lr, jax.tree.map(m.rgrad, params, grads))
        return otu.tree_sub(jax.tree.map(m.retr, params, step), params), state

    return optax.GradientTransformation(lambda params: optax.EmptyState(), update)


def radam(m, lr, b1=0.9, b2=0.999, eps=1e-8):
    """Riemannian Adam with scalar nu."""

    def leaf_inner(x, u, v):
        return sum(jax.tree.leaves(jax.tree.map(m.inner, x, u, v)))

    def init(params):
        mu = otu.tree_zeros_like(params)
        count = jnp.zeros((), jnp.int32)
        return optax.ScaleByAdamState(count, mu, leaf_inner(params, mu, mu))

    def update(grads, state, params):
        g = jax.tree.map(m.rgrad, params, grads)
        count = optax.safe_increment(state.count)
        mu = otu.tree_update_moment(g, state.mu, b1, 1)
        nu = b2 * state.nu + (1 - b2) * leaf_inner(params, g, g)
        scale = -lr / ((1 - b1**count) * (jnp.sqrt(nu / (1 - b2**count)) + eps))
        new_params = jax.tree.map(m.retr, params, otu.tree_scale(scale, mu))
        updates = otu.tree_sub(new_params, params)
        mu = jax.tree.map(m.proj, new_params, mu)
        return updates, optax.ScaleByAdamState(count, mu, nu)

    return optax.GradientTransformation(init, update)


def _tcg(m, x, grad, hvp, delta, max_iter, kappa, theta):
    """Solve the trust-region subproblem by truncated conjugate gradients."""
    norm0 = jnp.sqrt(m.inner(x, grad, grad))
    tol = norm0 * jnp.minimum(kappa, norm0**theta)

    def cond(carry):
        j, _, r, _, boundary = carry
        return (j < max_iter) & ~boundary & (jnp.sqrt(m.inner(x, r, r)) > tol)

    def body(carry):
        j, eta, r, d, _ = carry
        hd = hvp(d)
        d_hd = m.inner(x, d, hd)
        r_r = m.inner(x, r, r)
        alpha = r_r / d_hd
        eta_alpha = otu.tree_add_scale(eta, alpha, d)
        boundary = (d_hd <= 0) | (m.inner(x, eta_alpha, eta_alpha) >= delta**2)
        e_d = m.inner(x, eta, d)
        d_d = m.inner(x, d, d)
        tau = (jnp.sqrt(e_d**2 + d_d * (delta**2 - m.inner(x, eta, eta))) - e_d) / d_d
        eta = otu.tree_where(boundary, otu.tree_add_scale(eta, tau, d), eta_alpha)
        r = otu.tree_add_scale(r, alpha, hd)
        beta = m.inner(x, r, r) / r_r
        d = otu.tree_sub(otu.tree_scale(beta, d), r)
        return j + 1, eta, r, d, boundary

    zero = otu.tree_zeros_like(grad)
    descent = jax.tree.map(jnp.negative, grad)
    _, eta, _, _, boundary = lax.while_loop(cond, body, (0, zero, grad, descent, False))
    return eta, boundary


def rtr(
    m, f, x0, max_iter, delta0, delta_max, rho_prime, tcg_max_iter, tcg_kappa, tcg_theta
):
    """Riemannian trust-region."""

    def step(carry, _):
        x, delta = carry
        fx = f(x)
        grad, hvp = _linearize_rgrad(m, f, x)
        eta, boundary = _tcg(m, x, grad, hvp, delta, tcg_max_iter, tcg_kappa, tcg_theta)
        x_new = m.retr(x, eta)
        model_decrease = -m.inner(x, grad, eta) - 0.5 * m.inner(x, hvp(eta), eta)
        rho = (fx - f(x_new)) / model_decrease
        grad_norm = jnp.sqrt(m.inner(x, grad, grad))
        scalars = {"loss": fx, "grad_norm": grad_norm, "delta": delta, "rho": rho}
        grow = jnp.where(
            (rho > 0.75) & boundary, jnp.minimum(2 * delta, delta_max), delta
        )
        delta = jnp.where(rho < 0.25, delta / 4, grow)
        x = otu.tree_where(rho > rho_prime, x_new, x)
        return (x, delta), scalars

    return lax.scan(step, (x0, delta0), None, length=max_iter)

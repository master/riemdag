import jax
import jax.numpy as jnp
import optax
from jax import lax


def linearize_rgrad(m, f, x):
    g, dg = jax.linearize(lambda x: m.rgrad(x, jax.grad(f)(x)), x)
    return g, lambda v: m.proj(x, jax.tree.map(jnp.add, dg(v), m.christoffel(x, g, v)))


def rhvp(m, f, x, v):
    return linearize_rgrad(m, f, x)[1](v)


def _leaf_inner(m, x, u, v):
    return sum(jax.tree.leaves(jax.tree.map(m.inner, x, u, v)))


def rsgd(m, lr):
    def update(grads, state, params):
        step = jax.tree.map(lambda g: -lr * g, jax.tree.map(m.rgrad, params, grads))
        new_params = jax.tree.map(m.retr, params, step)
        return jax.tree.map(jnp.subtract, new_params, params), state

    return optax.GradientTransformation(lambda params: optax.EmptyState(), update)


def radam(m, lr, b1=0.9, b2=0.999, eps=1e-8):
    def init(params):
        mu = jax.tree.map(jnp.zeros_like, params)
        count = jnp.zeros((), jnp.int32)
        return optax.ScaleByAdamState(count, mu, _leaf_inner(m, params, mu, mu))

    def update(grads, state, params):
        g = jax.tree.map(m.rgrad, params, grads)
        count = optax.safe_increment(state.count)
        mu = jax.tree.map(lambda a, b: b1 * a + (1 - b1) * b, state.mu, g)
        nu = b2 * state.nu + (1 - b2) * _leaf_inner(m, params, g, g)
        scale = -lr / ((1 - b1**count) * (jnp.sqrt(nu / (1 - b2**count)) + eps))
        step = jax.tree.map(lambda a: scale * a, mu)
        new_params = jax.tree.map(m.retr, params, step)
        updates = jax.tree.map(jnp.subtract, new_params, params)
        mu = jax.tree.map(m.proj, new_params, mu)
        return updates, optax.ScaleByAdamState(count, mu, nu)

    return optax.GradientTransformation(init, update)


def _tcg(m, x, grad, hvp, delta, max_iter, kappa, theta):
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
        eta_alpha = jax.tree.map(lambda a, b: a + alpha * b, eta, d)
        boundary = (d_hd <= 0) | (m.inner(x, eta_alpha, eta_alpha) >= delta**2)
        e_d = m.inner(x, eta, d)
        d_d = m.inner(x, d, d)
        tau = (jnp.sqrt(e_d**2 + d_d * (delta**2 - m.inner(x, eta, eta))) - e_d) / d_d
        eta = jax.tree.map(
            lambda a, b, c: jnp.where(boundary, a + tau * b, c), eta, d, eta_alpha
        )
        r = jax.tree.map(lambda a, b: a + alpha * b, r, hd)
        beta = m.inner(x, r, r) / r_r
        d = jax.tree.map(lambda a, b: beta * b - a, r, d)
        return j + 1, eta, r, d, boundary

    zero = jax.tree.map(jnp.zeros_like, grad)
    descent = jax.tree.map(jnp.negative, grad)
    _, eta, _, _, boundary = lax.while_loop(cond, body, (0, zero, grad, descent, False))
    return eta, boundary


def rtr(
    m, f, x0, max_iter, delta0, delta_max, rho_prime, tcg_max_iter, tcg_kappa, tcg_theta
):
    def step(carry, _):
        x, delta = carry
        fx = f(x)
        grad, hvp = linearize_rgrad(m, f, x)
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
        x = jax.tree.map(lambda a, b: jnp.where(rho > rho_prime, a, b), x_new, x)
        return (x, delta), scalars

    return lax.scan(step, (x0, delta0), None, length=max_iter)

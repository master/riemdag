from functools import partial

import jax
import jax.numpy as jnp
import pytest

from riemdag.manifold import euclidean, product
from riemdag.optim import radam, rhvp, rsgd, rtr


def quadratic(target):
    return lambda x: 0.5 * jnp.sum((x - target) ** 2)


def exponential(a):
    return lambda x: jnp.sum(jnp.exp(x @ a))


def test_rhvp_symmetric(m, x, u, v, w):
    f = exponential(u)
    assert jnp.allclose(
        m.inner(x, rhvp(m, f, x, v), w), m.inner(x, v, rhvp(m, f, x, w)), rtol=1e-9
    )


def test_rhvp_taylor_at_critical_point(m, x, v):
    f = quadratic(x)
    curvature = 0.5 * m.inner(x, rhvp(m, f, x, v), v)
    ts = jnp.array([1e-2, 1e-3, 1e-4])
    residuals = jnp.array([jnp.abs(f(m.retr(x, t * v)) - curvature * t**2) for t in ts])
    assert jnp.polyfit(jnp.log(ts), jnp.log(residuals), 1)[0] >= 2.9


def test_rhvp_christoffel_limit(m, x, u, v):
    f = exponential(u)

    def g(x):
        return m.rgrad(x, jax.grad(f)(x))

    christoffel = -0.5 * m.proj(x, g(x) * v / x)

    def residual(t):
        difference = rhvp(m, f, x, v) - m.proj(x, (g(m.retr(x, t * v)) - g(x)) / t)
        return jnp.linalg.norm(difference - christoffel)

    assert residual(1e-4) < 0.2 * residual(1e-3)


@pytest.mark.parametrize(
    "make, steps", [(partial(rsgd, lr=2.0), 500), (partial(radam, lr=0.05), 3000)]
)
def test_first_order_converges(run, m, x, y, make, steps):
    x_final, values = run(make(m), quadratic(y), x, steps)
    assert values[-1] < 1e-10 * values[0]
    assert jnp.max(jnp.abs(x_final - y)) < 1e-6


def test_rtr_converges(m, x, y):
    (x_final, _), scalars = rtr(m, quadratic(y), x, 30, 1.0, 10.0, 0.1, 50, 0.1, 1.0)
    assert scalars["grad_norm"][-1] < 1e-9
    assert jnp.all(jnp.diff(scalars["loss"]) <= 0)
    assert jnp.allclose(x_final, y, atol=1e-8)


def test_rtr_product(m, x, y, d):
    def f(params):
        p, l = params
        return 0.5 * jnp.sum((p - y) ** 2) + 0.5 * jnp.sum((l - p) ** 2)

    manifold = product(m, euclidean())
    ((p, l), _), scalars = rtr(
        manifold, f, (x, jnp.zeros((d, d))), 30, 1.0, 10.0, 0.1, 100, 0.1, 1.0
    )
    assert scalars["grad_norm"][-1] < 1e-9
    assert jnp.allclose(p, y, atol=1e-8)
    assert jnp.allclose(l, y, atol=1e-8)

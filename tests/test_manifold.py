import jax
import jax.numpy as jnp

from riemdag.manifold import sinkhorn


def test_proj_idempotent(m, x, u):
    p = m.proj(x, u)
    assert jnp.allclose(m.proj(x, p), p, atol=1e-12)


def test_proj_tangent(m, x, u):
    p = m.proj(x, u)
    assert jnp.allclose(p.sum(0), 0, atol=1e-12)
    assert jnp.allclose(p.sum(1), 0, atol=1e-12)


def test_proj_fisher_orthogonal(m, x, u, w):
    assert jnp.abs(m.inner(x, u - m.proj(x, u), w)) < 1e-12


def test_rgrad_identity(m, x, u, w):
    assert jnp.allclose(m.inner(x, m.rgrad(x, u), w), jnp.sum(u * w), rtol=1e-10)


def test_retr_first_order(m, x, v):
    errors = [jnp.linalg.norm((m.retr(x, t * v) - x) / t - v) for t in (1e-2, 1e-3)]
    assert errors[1] < 0.2 * errors[0]


def test_retr_doubly_stochastic(m, x, v):
    y = m.retr(x, v)
    assert jnp.all(y > 0)
    assert jnp.allclose(y.sum(0), 1, atol=1e-10)
    assert jnp.allclose(y.sum(1), 1, atol=1e-10)


def test_sinkhorn_fixed_point(x):
    assert jnp.allclose(sinkhorn(jnp.log(x), 100), x, atol=1e-12)


def test_jit_and_vmap_agree(m, x, y, v, w):
    xs, vs = jnp.stack([x, y]), jnp.stack([v, w])
    for fn in (m.proj, m.retr):
        expected = jnp.stack([fn(x, v), fn(y, w)])
        assert jnp.allclose(jax.jit(fn)(x, v), expected[0], atol=1e-12)
        assert jnp.allclose(jax.vmap(fn)(xs, vs), expected, atol=1e-12)

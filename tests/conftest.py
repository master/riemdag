import jax
import optax
import pytest
from jax import lax

from riemdag.manifold import doubly_stochastic

jax.config.update("jax_enable_x64", True)


@pytest.fixture
def run():
    def run(opt, f, x0, steps):
        def step(carry, _):
            x, state = carry
            value, grad = jax.value_and_grad(f)(x)
            updates, state = opt.update(grad, state, x)
            return (optax.apply_updates(x, updates), state), value

        (x, _), values = lax.scan(step, (x0, opt.init(x0)), None, length=steps)
        return x, values

    return run


@pytest.fixture(params=[4, 7])
def d(request):
    return request.param


@pytest.fixture
def m():
    return doubly_stochastic(100)


@pytest.fixture
def keys(d):
    return jax.random.split(jax.random.key(d), 5)


@pytest.fixture
def x(m, d, keys):
    return m.random(keys[0], d)


@pytest.fixture
def y(m, d, keys):
    return m.random(keys[1], d)


@pytest.fixture
def u(d, keys):
    return jax.random.normal(keys[2], (d, d))


@pytest.fixture
def v(m, x, d, keys):
    return m.rgrad(x, jax.random.normal(keys[3], (d, d)))


@pytest.fixture
def w(m, x, d, keys):
    return m.rgrad(x, jax.random.normal(keys[4], (d, d)))

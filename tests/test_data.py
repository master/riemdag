import jax
import jax.numpy as jnp
import pytest

from riemdag.data import random_dag, sem, standardize


@pytest.fixture(params=["er", "sf"])
def kind(request):
    return request.param


def test_random_dag_acyclic(kind):
    graph = random_dag(jax.random.key(0), 20, kind, 2).astype(float)
    assert jnp.all(jnp.linalg.matrix_power(graph, 20) == 0)
    assert jnp.any(jnp.triu(graph))


def test_random_dag_edge_count(kind):
    keys = jax.random.split(jax.random.key(1), 100)
    counts = jax.vmap(lambda key: random_dag(key, 20, kind, 2).sum())(keys)
    assert jnp.abs(counts.mean() - 40) < 4


def test_sem_covariance():
    graph = random_dag(jax.random.key(2), 5, "er", 2)
    x, w = sem(jax.random.key(3), graph, 200000, (0.5, 2.0), 1.0, True)
    inverse = jnp.linalg.inv(jnp.eye(5) - w)
    covariance = inverse.T @ inverse
    assert jnp.allclose(x.T @ x / len(x), covariance, rtol=0.03, atol=0.03)
    magnitudes = jnp.abs(w[graph])
    assert jnp.all((magnitudes >= 0.5) & (magnitudes <= 2.0))
    assert jnp.any(w < 0) and jnp.any(w > 0)


def test_sem_noise_variances():
    graph = random_dag(jax.random.key(6), 6, "er", 2)
    ratios = []
    for equal_variance in (True, False):
        x, w = sem(jax.random.key(7), graph, 20000, (0.5, 2.0), 1.0, equal_variance)
        variances = (x @ (jnp.eye(6) - w)).var(0)
        ratios.append(variances.max() / variances.min())
    assert ratios[0] < 1.2 and ratios[1] > 1.5


def test_scale_free_hubs():
    keys = jax.random.split(jax.random.key(8), 20)

    def mean_max_in_degree(kind):
        graphs = jax.vmap(lambda key: random_dag(key, 50, kind, 2))(keys)
        return graphs.sum(1).max(1).mean()

    assert mean_max_in_degree("sf") > 1.5 * mean_max_in_degree("er")


def test_standardize():
    graph = random_dag(jax.random.key(4), 6, "sf", 2)
    x, _ = sem(jax.random.key(5), graph, 1000, (0.5, 2.0), 1.0, False)
    z = standardize(x)
    assert jnp.allclose(z.mean(0), 0, atol=1e-12)
    assert jnp.allclose(z.std(0), 1, atol=1e-12)

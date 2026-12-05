import jax
import jax.numpy as jnp
import optax
import pytest

from riemdag.dag import (
    adjacency,
    golem_loss,
    golem_nv_loss,
    loss,
    project_birkhoff,
    projected_gradient_step,
    round_permutation,
    sinkhorn_params_loss,
    weights,
)
from riemdag.data import random_dag, sem, standardize
from riemdag.metrics import order_accuracy, precision_recall_f1, shd
from riemdag.optim import radam


@pytest.fixture
def problem(d, keys):
    graph = random_dag(keys[0], d, "er", 1)
    data, w = sem(keys[1], graph, 1000, (0.5, 2.0), 1.0, True)
    reach = jnp.linalg.inv(jnp.eye(d) - graph) > 0
    p = jnp.eye(d)[:, jnp.argsort(reach.sum(1))]
    return graph, data, p, p.T @ w @ p


def test_loss_true_below_random(problem, m, d, keys):
    _, data, p, l = problem
    assert jnp.allclose(jnp.triu(l), 0)
    random_params = (m.random(keys[2], d), jax.random.normal(keys[3], (d, d)))
    assert loss((p, l), data, 0.0) < loss(random_params, data, 0.0)


def test_loss_terms(problem, u):
    _, data, p, l = problem
    without_edges = loss((p, jnp.triu(u)), data, 0.0)
    assert jnp.allclose(without_edges, jnp.sum(data**2) / (2 * len(data)))
    penalty = loss((p, l), data, 0.3) - loss((p, l), data, 0.0)
    assert jnp.allclose(penalty, 0.3 * jnp.abs(jnp.tril(l, -1)).sum())


def test_golem_loss_terms(problem, u, d, keys):
    _, data, p, _ = problem
    without_edges = golem_loss((p, jnp.triu(u)), data, 0.0)
    assert jnp.allclose(without_edges, 0.5 * d * jnp.log(jnp.sum(data**2)))
    q = jnp.eye(d)[jax.random.permutation(keys[3], d)]
    w = weights(q, u)
    assert abs(jnp.linalg.slogdet(jnp.eye(d) - w)[1]) < 1e-10
    fit = 0.5 * d * jnp.log(jnp.sum((data - data @ w) ** 2))
    assert jnp.allclose(golem_loss((q, u), data, 0.0), fit)


def test_golem_nv_loss_terms(problem, u, d, keys):
    _, data, p, _ = problem
    without_edges = golem_nv_loss((p, jnp.triu(u)), data, 0.0)
    assert jnp.allclose(without_edges, 0.5 * jnp.sum(jnp.log(jnp.sum(data**2, 0))))
    q = jnp.eye(d)[jax.random.permutation(keys[3], d)]
    residual = data - data @ weights(q, u)
    fit = 0.5 * jnp.sum(jnp.log(jnp.sum(residual**2, 0)))
    assert jnp.allclose(golem_nv_loss((q, u), data, 0.0), fit)


def test_loss_smoothing(problem, u, d):
    _, data, p, _ = problem
    exact = loss((p, u), data, 0.3)
    assert loss((p, u), data, 0.3, eps=0.0) == exact
    smooth = loss((p, u), data, 0.3, 0.1)
    assert 0 < exact - smooth < 0.3 * 0.1 * d**2


def test_adjacency_recovers_graph(problem):
    graph, _, p, l = problem
    assert jnp.array_equal(adjacency(p, l, 0.3), graph)
    assert order_accuracy(graph, p) == 1


def test_round_permutation(x, d, keys):
    r = round_permutation(x)
    assert jnp.all((r == 0) | (r == 1))
    assert jnp.all(r.sum(0) == 1) and jnp.all(r.sum(1) == 1)
    perms = jax.vmap(lambda k: jnp.eye(d)[jax.random.permutation(k, d)])
    others = perms(jax.random.split(keys[2], 20))
    assert jnp.all(jnp.sum(r * x) >= jnp.sum(others * x, axis=(1, 2)))


def test_sinkhorn_params_shares_start(x, d, keys):
    l = jax.random.normal(keys[2], (d, d))
    data = jax.random.normal(keys[3], (50, d))
    theta = 2 * jnp.log(x) + jax.random.normal(keys[4], (1, d))
    relaxed = sinkhorn_params_loss((theta, l), data, 0.1, 2.0, 100)
    assert jnp.allclose(relaxed, loss((x, l), data, 0.1))
    noisy = sinkhorn_params_loss((theta, l), data, 0.1, 2.0, 100, keys[4])
    shifted = theta + jax.random.gumbel(keys[4], theta.shape)
    assert noisy == sinkhorn_params_loss((shifted, l), data, 0.1, 2.0, 100)
    assert jnp.isfinite(noisy) and noisy != relaxed


def test_project_birkhoff(m, x, u, d, keys):
    assert jnp.allclose(project_birkhoff(x, 1000), x, atol=1e-8)
    projected = project_birkhoff(u, 1000)
    assert jnp.all(projected >= 0)
    assert jnp.allclose(projected.sum(0), 1, atol=1e-6)
    assert jnp.allclose(projected.sum(1), 1, atol=1e-6)
    others = jax.vmap(lambda k: m.random(k, d))(jax.random.split(keys[2], 20))
    distances = jnp.linalg.norm(others - u, axis=(1, 2))
    assert jnp.all(jnp.linalg.norm(projected - u) <= distances)
    v = m.rgrad(x, u)
    step = projected_gradient_step(x, v, 1e-3, 0.5, 1000)
    assert jnp.allclose(step, x - 0.5e-3 * v, atol=1e-9)


def test_first_order_arm_decreases_loss(run, problem, m, d, keys):
    _, data, _, _ = problem
    data = standardize(data)
    params = (m.random(keys[2], d), jnp.zeros((d, d)))
    arm = {"p": radam(m, 0.01), "l": optax.adam(0.01)}
    opt = optax.multi_transform(arm, ("p", "l"))
    (p, _), values = run(opt, lambda params: loss(params, data, 0.0), params, 300)
    assert values[-1] < 0.7 * values[0]
    assert jnp.allclose(p.sum(0), 1, atol=1e-8)
    assert jnp.allclose(p.sum(1), 1, atol=1e-8)


def test_metrics_on_chain():
    chain = jnp.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], bool)
    extra = chain.at[0, 2].set(True)
    assert shd(chain, chain.T) == 2
    assert shd(chain, chain) == 0
    assert shd(chain, extra) == 1
    assert shd(chain, jnp.zeros_like(chain)) == 2
    scores = jnp.array(precision_recall_f1(chain, chain.T))
    assert jnp.array_equal(scores, jnp.zeros(3))
    scores = jnp.array(precision_recall_f1(chain, extra))
    assert jnp.allclose(scores, jnp.array([2 / 3, 1.0, 0.8]))
    scores = jnp.array(precision_recall_f1(chain, jnp.zeros_like(chain)))
    assert jnp.array_equal(scores, jnp.zeros(3))
    assert order_accuracy(chain, jnp.eye(3)[jnp.array([2, 1, 0])]) == 1
    assert order_accuracy(chain, jnp.eye(3)) == 0
    assert order_accuracy(chain, jnp.eye(3)[jnp.array([1, 2, 0])]) == 0.5

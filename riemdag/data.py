import jax
import jax.numpy as jnp
from jax import lax


def erdos_renyi(key, d, degree):
    return jnp.tril(jax.random.bernoulli(key, 2 * degree / (d - 1), (d, d)), -1)


def scale_free(key, d, degree):
    nodes = jnp.arange(d)

    def attach(node_degree, inputs):
        key, j = inputs
        gumbel = jax.random.gumbel(key, (d,))
        scores = jnp.where(nodes < j, jnp.log1p(node_degree) + gumbel, -jnp.inf)
        chosen = jnp.zeros(d, bool).at[jnp.argsort(-scores)[:degree]].set(True)
        row = chosen & jnp.isfinite(scores)
        return node_degree + row + row.sum() * (nodes == j), row

    keys = jax.random.split(key, d)
    return lax.scan(attach, jnp.zeros(d), (keys, nodes))[1]


def random_dag(key, d, kind, degree):
    key_graph, key_perm = jax.random.split(key)
    lower = {"er": erdos_renyi, "sf": scale_free}[kind](key_graph, d, degree)
    perm = jax.random.permutation(key_perm, d)
    return lower[perm][:, perm]


def sem(key, adjacency, n, weight_range, noise_scale, equal_variance):
    d = adjacency.shape[0]
    key_magnitude, key_sign, key_sigma, key_noise = jax.random.split(key, 4)
    low, high = weight_range
    magnitude = jax.random.uniform(key_magnitude, (d, d), minval=low, maxval=high)
    w = adjacency * jax.random.rademacher(key_sign, (d, d)) * magnitude
    sigma = jnp.ones(d)
    if not equal_variance:
        sigma = jax.random.uniform(key_sigma, (d,), minval=0.5, maxval=2.0)
    noise = noise_scale * sigma * jax.random.normal(key_noise, (n, d))
    return jnp.linalg.solve(jnp.eye(d) - w.T, noise.T).T, w


def standardize(x):
    return (x - x.mean(0)) / x.std(0)

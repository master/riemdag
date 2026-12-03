"""DAG learning metrics."""

import jax.numpy as jnp


def shd(a_true, a_pred):
    """Skeleton differences plus reversed edges between adjacencies."""
    skeleton = (a_true | a_true.T) ^ (a_pred | a_pred.T)
    reversed_edges = a_pred & ~a_true & a_true.T
    return jnp.sum(jnp.tril(skeleton)) + jnp.sum(reversed_edges)


def precision_recall_f1(a_true, a_pred):
    """Edge precision, recall, and F1."""
    tp = jnp.sum(a_true & a_pred)
    n_pred, n_true = jnp.sum(a_pred), jnp.sum(a_true)
    counts = jnp.maximum(jnp.array([n_pred, n_true, n_pred + n_true]), 1)
    return tuple(jnp.array([tp, tp, 2 * tp]) / counts)

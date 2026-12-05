"""Run an experiment."""

import argparse
import atexit
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb

from riemdag import dag, data, manifold, metrics, optim

SINKHORN_ITER = 100
BIRKHOFF_ITER = 1000
ALPHA = 0.5
THRESHOLD = 0.3
MIN_ENTRY = 1e-3
PATIENCE = 50
WARMUP = 200
INTERIOR = ("rsgd", "radam", "rtr")
FIXED = ("oracle", "random")
OBJECTIVES = {"ls": dag.loss, "golem": dag.golem_loss, "notears": dag.notears_loss}
OBJECTIVES["golem_nv"] = dag.golem_nv_loss
CONSTANTS = {
    "sinkhorn_iter": SINKHORN_ITER,
    "birkhoff_iter": BIRKHOFF_ITER,
    "alpha": ALPHA,
    "threshold": THRESHOLD,
    "min_entry": MIN_ENTRY,
    "patience": PATIENCE,
    "warmup": WARMUP,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--arm", required=True, choices=["rsgd", "radam", "rtr", "a0", "b", *FIXED]
    )
    parser.add_argument("--d", type=int)
    parser.add_argument("--graph")
    parser.add_argument("--sem", choices=["ev", "nv"])
    parser.add_argument("--scale", choices=["raw", "std"])
    parser.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--eta", type=float)
    parser.add_argument("--delta0", type=float)
    parser.add_argument("--lam", type=float, default=0.0)
    parser.add_argument("--eps", type=float, default=0.0)
    parser.add_argument("--stop", choices=["budget", "entry", "round"])
    parser.add_argument("--objective", choices=list(OBJECTIVES), default="ls")
    parser.add_argument("--data")
    return parser.parse_args()


def init(config):
    """Start a W&B run for config."""
    run = wandb.init(
        project="riemdag",
        entity="king-ai-labs",
        mode="offline" if wandb.api.api_key is None else None,
        job_type=config["job_type"],
        tags=config["tags"],
        config=config,
    )
    wandb.define_metric("*", step_metric="step")
    atexit.register(run.finish)
    return run


def loss(arm, objective, x, lam, eps, params):
    """Evaluate the objective with penalty weight lam and smoothing eps at params on x."""
    if arm == "a0":
        return dag.sinkhorn_params_loss(
            params, x, lam, 1.0, SINKHORN_ITER, eps=eps, objective=OBJECTIVES[objective]
        )
    return OBJECTIVES[objective](params, x, lam, eps)


def report(arm, params, new_params, value, grad_norm):
    """Return the P and L leaves, the scalars, and a finiteness flag."""
    theta, l = params
    p = manifold.sinkhorn(theta, SINKHORN_ITER) if arm == "a0" else theta
    leaf = new_params[0]
    ok = jnp.all(jnp.isfinite(leaf)) & (leaf.min() > 0 if arm in INTERIOR else True)
    return (p, l), {"loss": value, "grad_norm": grad_norm, "min_entry": p.min()}, ok


def permutation(arm, key, graph):
    """Return a topological order of graph as a permutation matrix, or a seeded one."""
    d = graph.shape[0]
    if arm == "random":
        return jnp.eye(d)[jax.random.permutation(key, d)]
    reach = jnp.linalg.inv(jnp.eye(d) - graph) > 0.5
    p = jnp.eye(d)[:, jnp.argsort(reach.sum(1))]
    assert jnp.all(jnp.triu(p.T @ graph @ p) == 0)
    return p


def birkhoff(eta, g, p):
    """Return the projected-gradient displacement of p."""
    return dag.projected_gradient_step(p, g, eta, ALPHA, BIRKHOFF_ITER) - p


def rtr_step(arm, d, pm, f, carry):
    """Take one trust-region step and report its scalars."""
    tcg_iter = 2 * d**2
    new, s = optim.rtr(pm, f, carry[0], 1, carry[1], 10.0, 0.1, tcg_iter, 0.1, 1.0)
    pl, scalars, ok = report(arm, carry[0], new[0], s["loss"][0], s["grad_norm"][0])
    return new, pl, {**scalars, "delta": s["delta"][0], "rho": s["rho"][0]}, ok


def first_order_step(arm, mp, f, opt, carry):
    """Take one optax step and report its scalars."""
    params, state = carry
    value, grads = jax.value_and_grad(f)(params)
    updates, state = opt.update(grads, state, params)
    new_params = optax.apply_updates(params, updates)
    rg = mp.rgrad(params[0], grads[0])
    on_p = 0.0 if arm in FIXED else mp.inner(params[0], rg, rg)
    norm = jnp.sqrt(on_p + jnp.sum(grads[1] ** 2))
    return (new_params, state), *report(arm, params, new_params, value, norm)


def main():
    """Build the problem and the arm, run to the stop, score, and log."""
    args = parse_args()
    jax.config.update("jax_enable_x64", True)
    run = init(
        {**vars(args), **CONSTANTS, "job_type": "experiment", "tags": [args.tag]}
    )
    key_graph, key_sem, key_start = jax.random.split(jax.random.key(args.seed), 3)
    if args.data:
        file = np.load(args.data)
        graph, x = jnp.asarray(file["B"]), jnp.asarray(file["X"])
    else:
        graph = data.random_dag(key_graph, args.d, args.graph[:2], int(args.graph[2:]))
        x, _ = data.sem(key_sem, graph, args.n, (0.5, 2.0), 1.0, args.sem == "ev")
        x = data.standardize(x) if args.scale == "std" else x
    m = manifold.doubly_stochastic(SINKHORN_ITER)
    mp = m if args.arm in INTERIOR else manifold.euclidean()
    if args.arm in FIXED:
        p0 = permutation(args.arm, key_start, graph)
    else:
        p0 = m.random(key_start, args.d)
    params = (jnp.log(p0) if args.arm == "a0" else p0, jnp.zeros((args.d, args.d)))
    f = partial(loss, args.arm, args.objective, x, args.lam, args.eps)
    if args.arm == "rtr":
        pm = manifold.product(m, manifold.euclidean())
        carry = (params, jnp.asarray(args.delta0))
        step = jax.jit(partial(rtr_step, args.arm, args.d, pm, f))
    else:
        adam = optax.adam(args.lr)
        on_p = {"rsgd": optim.rsgd(m, args.lr), "radam": optim.radam(m, args.lr)}
        b = optax.stateless(partial(jax.tree.map, partial(birkhoff, args.eta)))
        on_p |= {"a0": adam, "b": b} | dict.fromkeys(FIXED, optax.set_to_zero())
        opt = optax.multi_transform({"p": on_p[args.arm], "l": adam}, ("p", "l"))
        carry = (params, opt.init(params))
        step = jax.jit(partial(first_order_step, args.arm, mp, f, opt))
    start = time.perf_counter()
    taken, unchanged, previous = 0, 0, jnp.zeros((args.d, args.d))
    while True:
        new_carry, (p, l), scalars, ok = step(carry)
        jax.block_until_ready(new_carry)
        elapsed = time.perf_counter() - start
        scalars = {k: float(v) for k, v in scalars.items()}
        if args.stop == "round":
            rounded = dag.round_permutation(p)
            settled = taken >= WARMUP and jnp.array_equal(rounded, previous)
            unchanged = unchanged + 1 if settled else 0
            previous = rounded
        run.log({**scalars, "time": elapsed, "step": taken}, step=taken)
        taken += 1
        stop = args.stop == "entry" and scalars["min_entry"] < MIN_ENTRY
        stop |= args.stop == "round" and unchanged >= PATIENCE
        if stop or not ok or taken >= args.steps:
            break
        carry = new_carry
    if ok and not stop:
        _, (p, l), scalars, _ = step(new_carry)
        scalars = {k: float(v) for k, v in scalars.items()}
    rounded = dag.round_permutation(p)
    a_pred = dag.adjacency(rounded, l, THRESHOLD)
    precision, recall, f1 = metrics.precision_recall_f1(graph, a_pred)
    row = {
        "seed": args.seed,
        "shd": int(metrics.shd(graph, a_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "edges": int(a_pred.sum()),
        "order_accuracy": float(metrics.order_accuracy(graph, rounded)),
        "time": elapsed,
        "steps": taken,
        "loss": scalars["loss"],
        "grad_norm": scalars["grad_norm"],
    }
    run.log({"results": wandb.Table(columns=list(row), data=[list(row.values())])})
    run.summary.update(row)
    print(row)


if __name__ == "__main__":
    main()

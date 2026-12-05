"""Sparse changes to two-path routing in a synthetic data-center fabric.

Run: python -m examples.sparse_routing --dtype float64 --backend cpu
Demand conservation and nonnegative path flows are hard constraints. Link
capacity is a normalization for the congestion cost, not a hard constraint.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jaxcd.blocks import index_block
from jaxcd.objectives import Reduce, Sum, Term
from jaxcd.operators import l1_box_prox
from jaxcd.optimizers import SGD
from jaxcd.solver import build_solver
from ._common import configure, parser, plotting, save_json, timed_solve


def make_problem(dtype=jnp.float64):
    demand = np.array([1.4, 1., .8, 1.2, .9, 1.1, .7, 1.3])
    corridor_a = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    corridor_b = np.array([1, 1, 2, 2, 2, 0, 0, 1])
    # Three alternative two-link corridors connect one ingress/egress pair.
    # Each commodity may use two of them. Columns are path-incidence vectors.
    path_a, path_b = np.zeros((6, 8)), np.zeros((6, 8))
    for j in range(8):
        path_a[[corridor_a[j], corridor_a[j] + 3], j] = 1
        path_b[[corridor_b[j], corridor_b[j] + 3], j] = 1
    base_a = demand * np.array([.95, .9, .9, .85, .8, .9, .8, .85])
    base_b = demand - base_a
    capacity = np.array([3., 3.7, 3.8, 3., 3.7, 3.8])
    background = np.array([.2, .15, .4, .2, .15, .4])
    base_load = path_a @ base_a + path_b @ base_b + background
    data = {"path_a": path_a, "path_b": path_b, "B": path_a - path_b,
            "demand": demand, "base_a": base_a, "base_b": base_b,
            "capacity": capacity, "base_load": base_load,
            "ridge": .04, "lambda": .16,
            "weights": np.array([1., 1.4, .9, 1.8, 2.5, 3., 3., 3.])}
    return {k: jnp.asarray(v, dtype=dtype) for k, v in data.items()}


def objective_tree():
    """Construct the smooth sparse-routing objective.

    Returns
    -------
    callable
        A JAX-compatible objective with signature ``objective(params, data)``.
        Calling it must return one real floating-point scalar JAX array.  The
        return value is an objective *function/tree*, not an objective value
        evaluated at a particular routing decision.

    Runtime inputs
    --------------
    ``params`` is a mapping with one optimized entry:

    ``params["shift"]``
        Floating JAX array with shape ``(num_commodities,)``.  A positive entry
        moves that commodity's traffic from its path B allocation toward its
        path A allocation; a negative entry moves traffic in the opposite
        direction.

    ``data`` is the mapping produced by :func:`make_problem`.  The fields
    relevant to the smooth objective are:

    ``data["B"]``
        Floating array with shape ``(num_links, num_commodities)`` describing
        how one unit of each shift changes aggregate link loads.
    ``data["base_load"]`` and ``data["capacity"]``
        Floating arrays with shape ``(num_links,)`` containing the baseline
        link loads and normalization capacities.
    ``data["ridge"]``
        Scalar floating JAX array controlling the smooth adjustment cost.

    The remaining fields describe topology, feasible shift intervals, and the
    nonsmooth sparsity penalty configured in :func:`make_solver`.  Do not add
    that nonsmooth contribution to this smooth objective as well.

    The implementation must preserve the floating dtype of its inputs, use
    JAX operations on numerical values, and remain usable with ``jax.jit``,
    ``jax.grad``, and ``jax.vmap``.  Do not convert traced values to NumPy
    arrays or Python ``float`` objects.
    """
    # STUDENT TODO: construct and return the smooth scalar objective tree.
    # The supplied Term, Reduce, and Sum utilities may be composed as needed.
    return Sum(
        Term(lambda params, data: 0.5 * jnp.sum(jnp.square(
            (data["base_load"] + data["B"] @ params["shift"]) / data["capacity"]
        )), name="normalized_load"),
        Term(lambda params, data: 0.5 * data["ridge"] * jnp.sum(
            jnp.square(params["shift"])
        ), name="reconfiguration_cost"),
    )


def make_solver(data, sweeps=300):
    """Build the coordinate solver for sparse two-path routing.

    Parameters
    ----------
    data : mapping
        The mapping returned by :func:`make_problem`.  ``B`` has shape
        ``(num_links, num_commodities)``; ``capacity`` and ``base_load`` have
        shape ``(num_links,)``; ``demand``, ``base_a``, ``base_b``, and
        ``weights`` have shape ``(num_commodities,)``; and ``ridge`` and
        ``lambda`` are scalar JAX arrays.  Values have the selected floating
        dtype.
    sweeps : int
        Positive, static number of complete coordinate sweeps.

    Returns
    -------
    callable
        A pure solver with the interface
        ``solve(initial_params, solve_data, hyper=None, key=None, state=None)``.
        It returns :class:`jaxcd.types.Result`.  In particular,
        ``result.params["shift"]`` must retain shape ``(num_commodities,)``
        and the input floating dtype; ``result.history`` contains one entry for
        the initial point and one for each completed sweep.

    Notes
    -----
    The common assembly is supplied below.  Configure one scalar coordinate
    block for every commodity shift.  For each coordinate, the student-provided
    learning rate must be either a scalar or a callable
    ``(step_context, optimizer_state) -> scalar``.  The proximal operator must
    have the operator interface expected by :func:`index_block` and enforce
    the application penalty and the coordinate interval that preserves valid
    path allocations.

    The reporting regularizer must have signature
    ``regularizer(params, runtime_data) -> scalar``.  It contributes to the
    recorded objective but is not differentiated by the smooth update.  Read
    numerical values from ``step_context.data`` or ``runtime_data`` rather
    than closing over the numerical values in this function's ``data``
    argument.  The driver changes the regularization weight without rebuilding
    the solver when it evaluates the regularization path.
    """
    blocks = []
    for j in range(data["demand"].shape[0]):
        # STUDENT TODO: define ``learning_rate`` and ``proximal_operator`` for
        # coordinate j.  Both must use dynamic values from the step context.
        # ``learning_rate`` returns one scalar with a compatible dtype.
        # ``proximal_operator`` returns a configured operator; it is not an
        # already-updated decision value.
        def learning_rate(context, state, j=j):
            column = context.data["B"][:, j] / context.data["capacity"]
            return 1.0 / (jnp.sum(jnp.square(column)) + context.data["ridge"])

        proximal_operator = l1_box_prox(
            weight=lambda context, j=j: (context.data["lambda"]
                                         * context.data["weights"][j]),
            lower=lambda context, j=j: -context.data["base_a"][j],
            upper=lambda context, j=j: context.data["base_b"][j],
        )
        blocks.append(
            index_block(
                ("shift",),
                j,
                SGD(),
                learning_rate,
                prox=proximal_operator,
                name=f"commodity_{j}",
            )
        )

    # STUDENT TODO: define ``regularizer(params, runtime_data)`` for reporting
    # the nonsmooth contribution to the full objective.  Return a scalar JAX
    # array with the same floating dtype as params["shift"].
    def regularizer(params, runtime_data):
        return runtime_data["lambda"] * jnp.sum(
            runtime_data["weights"] * jnp.abs(params["shift"])
        )
    return build_solver(
        objective_tree(),
        blocks,
        sweeps=sweeps,
        regularizer=regularizer,
    )


def run(dtype=jnp.float64, output_dir=Path("results/routing"), sweeps=300):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = make_problem(dtype)
    initial = {"shift": jnp.zeros_like(data["demand"])}
    solve = make_solver(data, sweeps)
    result, timing = timed_solve(solve, initial, data)
    z = np.asarray(result.params["shift"])
    B, capacity, base_load = (np.asarray(data[k]) for k in ("B", "capacity", "base_load"))
    base_a, base_b = (np.asarray(data[k]) for k in ("base_a", "base_b"))
    lam = float(data["lambda"])
    initial_utilization = base_load / capacity
    final_a, final_b = base_a + z, base_b - z
    utilization = (base_load + B @ z) / capacity

    lambdas = jnp.asarray(np.geomspace(.002, 1.2, 18), dtype=dtype)
    def solve_at(lamb):
        return solve(initial, {**data, "lambda": lamb}).params["shift"]
    paths = jax.jit(jax.vmap(solve_at))(lambdas)
    jax.block_until_ready(paths)
    report = {
        "example": "synthetic_sparse_two_path_routing",
        "dtype": str(result.params["shift"].dtype),
        "device": str(next(iter(result.params["shift"].devices()))),
        "sweeps": sweeps, "num_commodities": int(z.size),
        "changed_commodities": int(np.count_nonzero(np.abs(z) > 1e-6)),
        "lambda": lam,
        "initial_objective": float(result.history.objective[0]),
        "final_objective": float(result.history.objective[-1]),
        "initial_max_link_utilization": float(initial_utilization.max()),
        "final_max_link_utilization": float(utilization.max()),
        "final_max_capacity_excess": float(np.maximum(base_load + B @ z - capacity, 0).max()),
        "minimum_path_flow": float(min(final_a.min(), final_b.min())),
        "demand_conservation_error_inf": float(np.max(np.abs(final_a + final_b - np.asarray(data["demand"])))),
        "model_scope": "Synthetic aggregate corridors; demand/nonnegativity hard, link capacities soft via utilization objective.",
        **timing,
    }
    np.savez(output_dir / "routing_results.npz", shift=z,
             base_path_a=base_a, base_path_b=base_b, final_path_a=final_a, final_path_b=final_b,
             initial_utilization=initial_utilization, final_utilization=utilization,
             objective=np.asarray(result.history.objective),
             lambdas=np.asarray(lambdas), regularization_path=np.asarray(paths))
    plt = plotting()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    axes[0, 0].plot(result.history.objective, color="#087e8b")
    axes[0, 0].set(title="Regularized objective", xlabel="Coordinate sweep", ylabel="Objective")
    axes[0, 1].bar(np.arange(z.size) + 1, z, color="#12395b")
    axes[0, 1].set(title="Changed traffic commodities", xlabel="Commodity", ylabel="Traffic moved to path A")
    positions = np.arange(capacity.size)
    axes[1, 0].bar(positions - .18, initial_utilization, width=.36, color="#c7792b", label="Baseline")
    axes[1, 0].bar(positions + .18, utilization, width=.36, color="#087e8b", label="After routing")
    axes[1, 0].axhline(1, color="#777777", linewidth=1, label="Nominal capacity")
    axes[1, 0].set(title="Link utilization", xlabel="Link", ylabel="Load / capacity", xticks=positions, xticklabels=positions + 1)
    axes[1, 0].legend(fontsize=8)
    paths_np = np.asarray(paths)
    counts = np.count_nonzero(np.abs(paths_np) > 1e-6, axis=1)
    axes[1, 1].semilogx(np.asarray(lambdas), counts, "o-", color="#12395b")
    axes[1, 1].set(title="Vectorized sparsity tradeoff", xlabel="Sparsity weight", ylabel="Changed commodities", ylim=(-.3, z.size + .3))
    fig.suptitle("Sparse rerouting | synthetic data-center corridors", fontsize=15, fontweight="bold")
    fig.savefig(output_dir / "sparse_routing.png", dpi=180)
    plt.close(fig)
    save_json(output_dir / "routing_report.json", report)
    return report


if __name__ == "__main__":
    args = parser(__doc__, "results/routing").parse_args()
    chosen_dtype, device = configure(args)
    with jax.default_device(device):
        run(chosen_dtype, args.output_dir, args.sweeps)

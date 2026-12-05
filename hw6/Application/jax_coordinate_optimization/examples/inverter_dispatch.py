"""Sparse reactive inverter support in a synthetic linearized feeder.

Run: python -m examples.inverter_dispatch --dtype float64 --backend cpu
Voltage regulation is a soft objective; reactive capability boxes are hard.
This example is not a nonlinear AC optimal-power-flow implementation.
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
    buses = np.linspace(0.08, 1.0, 12)
    inverters = np.linspace(0.12, 1.0, 10)
    H = (0.065 * np.minimum(buses[:, None], inverters[None, :])
         + 0.008 * np.exp(-np.abs(buses[:, None] - inverters[None, :]) / 0.12))
    v0 = 1.0 + 0.016 + 0.035 * buses + 0.004 * np.sin(3 * np.pi * buses)
    data = {"H": H, "v0": v0, "target": np.ones(12),
            "ridge": 0.002, "lambda": 0.0022,
            "qmax": np.linspace(0.24, 0.42, 10)}
    return {k: jnp.asarray(v, dtype=dtype) for k, v in data.items()}


def objective_tree():
    """Construct the smooth inverter-dispatch objective.

    Returns
    -------
    callable
        A JAX-compatible objective with signature ``objective(params, data)``.
        Calling it must return one real floating-point scalar JAX array.  The
        return value is an objective *function/tree*, not an objective value
        evaluated at a particular decision vector.

    Runtime inputs
    --------------
    ``params`` is a mapping with one optimized entry:

    ``params["q"]``
        Floating JAX array with shape ``(num_inverters,)``.  Entry ``j`` is the
        requested reactive adjustment for inverter ``j``.

    ``data`` is the mapping produced by :func:`make_problem`.  The fields
    relevant to the smooth objective are:

    ``data["H"]``
        Floating array with shape ``(num_buses, num_inverters)``.  It maps
        inverter adjustments to the modeled change at each monitored bus.
    ``data["v0"]`` and ``data["target"]``
        Floating arrays with shape ``(num_buses,)`` containing the baseline
        and desired bus values.
    ``data["ridge"]``
        Scalar floating JAX array controlling the smooth actuation cost.

    ``data["lambda"]`` and ``data["qmax"]`` belong to the nonsmooth penalty
    and hard bounds configured in :func:`make_solver`; do not include those
    contributions in this smooth objective as well.

    The implementation must preserve the floating dtype of its inputs, use
    JAX operations on numerical values, and remain usable with ``jax.jit``,
    ``jax.grad``, and ``jax.vmap``.  Do not convert traced values to NumPy
    arrays or Python ``float`` objects.
    """
    # STUDENT TODO: construct and return the smooth scalar objective tree.
    # The supplied Term, Reduce, and Sum utilities may be composed as needed.
    return Sum(
        Term(lambda params, data: 0.5 * jnp.sum(jnp.square(
            data["v0"] + data["H"] @ params["q"] - data["target"]
        )), name="voltage_error"),
        Term(lambda params, data: 0.5 * data["ridge"] * jnp.sum(
            jnp.square(params["q"])
        ), name="actuation_cost"),
    )


def make_solver(data, sweeps=300):
    """Build the coordinate solver for inverter dispatch.

    Parameters
    ----------
    data : mapping
        The mapping returned by :func:`make_problem`.  ``H`` has shape
        ``(num_buses, num_inverters)``; ``qmax`` has shape
        ``(num_inverters,)``; and ``ridge`` and ``lambda`` are scalar JAX
        arrays.  Values have the selected floating dtype.
    sweeps : int
        Positive, static number of complete coordinate sweeps.

    Returns
    -------
    callable
        A pure solver with the interface
        ``solve(initial_params, solve_data, hyper=None, key=None, state=None)``.
        It returns :class:`jaxcd.types.Result`.  In particular,
        ``result.params["q"]`` must retain shape ``(num_inverters,)`` and the
        input floating dtype; ``result.history`` contains one entry for the
        initial point and one for each completed sweep.

    Notes
    -----
    The common assembly is supplied below.  Configure one scalar coordinate
    block for every entry of ``q``.  For each coordinate, the student-provided
    learning rate must be either a scalar or a callable
    ``(step_context, optimizer_state) -> scalar``.  The proximal operator must
    have the operator interface expected by :func:`index_block` and enforce
    the application penalty and the coordinate's capability interval.

    The reporting regularizer must have signature
    ``regularizer(params, runtime_data) -> scalar``.  It contributes to the
    recorded objective but is not differentiated by the smooth update.  Read
    numerical values from ``step_context.data`` or ``runtime_data`` rather
    than closing over the numerical values in this function's ``data``
    argument.  The driver changes the regularization weight without rebuilding
    the solver when it evaluates the regularization path.
    """
    blocks = []
    for j in range(data["H"].shape[1]):
        # STUDENT TODO: define ``learning_rate`` and ``proximal_operator`` for
        # coordinate j.  Both must use dynamic values from the step context.
        # ``learning_rate`` returns one scalar with a compatible dtype.
        # ``proximal_operator`` returns a configured operator; it is not an
        # already-updated decision value.
        # Capture only the index; numerical data remain dynamic at solve time.
        def learning_rate(context, state, j=j):
            curvature = jnp.sum(jnp.square(context.data["H"][:, j]))
            return 1.0 / (curvature + context.data["ridge"])

        proximal_operator = l1_box_prox(
            weight=lambda context: context.data["lambda"],
            lower=lambda context, j=j: -context.data["qmax"][j],
            upper=lambda context, j=j: context.data["qmax"][j],
        )
        blocks.append(
            index_block(
                ("q",),
                j,
                SGD(),
                learning_rate,
                prox=proximal_operator,
                name=f"inverter_{j}",
            )
        )

    # STUDENT TODO: define ``regularizer(params, runtime_data)`` for reporting
    # the nonsmooth contribution to the full objective.  Return a scalar JAX
    # array with the same floating dtype as params["q"].
    def regularizer(params, runtime_data):
        return runtime_data["lambda"] * jnp.sum(jnp.abs(params["q"]))
    return build_solver(
        objective_tree(),
        blocks,
        sweeps=sweeps,
        regularizer=regularizer,
    )


def run(dtype=jnp.float64, output_dir=Path("results/inverter"), sweeps=300):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = make_problem(dtype)
    initial = {"q": jnp.zeros(data["H"].shape[1], dtype=dtype)}
    solve = make_solver(data, sweeps)
    result, timing = timed_solve(solve, initial, data)
    q = np.asarray(result.params["q"])
    H, v0, target = (np.asarray(data[k]) for k in ("H", "v0", "target"))
    lam = float(data["lambda"])
    qmax = np.asarray(data["qmax"])
    voltages = v0 + H @ q

    lambdas = jnp.asarray(np.geomspace(0.0001, 0.02, 15), dtype=dtype)
    def solve_at(lamb):
        return solve(initial, {**data, "lambda": lamb}).params["q"]
    paths = jax.jit(jax.vmap(solve_at))(lambdas)
    jax.block_until_ready(paths)

    report = {
        "example": "synthetic_sparse_inverter_dispatch",
        "dtype": str(result.params["q"].dtype),
        "device": str(next(iter(result.params["q"].devices()))),
        "sweeps": sweeps, "num_inverters": int(q.size),
        "active_inverters": int(np.count_nonzero(np.abs(q) > 1e-6)),
        "lambda": lam,
        "initial_objective": float(result.history.objective[0]),
        "final_objective": float(result.history.objective[-1]),
        "initial_voltage_rms_error": float(np.sqrt(np.mean((v0 - target) ** 2))),
        "final_voltage_rms_error": float(np.sqrt(np.mean((voltages - target) ** 2))),
        "initial_max_voltage": float(v0.max()),
        "final_max_voltage": float(voltages.max()),
        "capability_violation": float(np.maximum(np.abs(q) - qmax, 0).max()),
        "model_scope": "Synthetic linear sensitivity model; voltage targets are soft, capability bounds are hard.",
        **timing,
    }
    np.savez(output_dir / "inverter_results.npz", q=q,
             initial_voltage=v0, final_voltage=voltages,
             objective=np.asarray(result.history.objective),
             lambdas=np.asarray(lambdas), regularization_path=np.asarray(paths))
    plt = plotting()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    axes[0, 0].plot(result.history.objective, color="#087e8b")
    axes[0, 0].set(title="Regularized objective", xlabel="Coordinate sweep", ylabel="Objective")
    axes[0, 1].bar(np.arange(q.size) + 1, q, color="#12395b")
    axes[0, 1].set(title="Selected inverter actions", xlabel="Inverter", ylabel="Reactive adjustment (normalized)")
    axes[1, 0].plot(np.arange(v0.size) + 1, v0, "o--", color="#c7792b", label="Baseline")
    axes[1, 0].plot(np.arange(v0.size) + 1, voltages, "o-", color="#087e8b", label="Controlled")
    axes[1, 0].axhline(1.0, color="#777777", linewidth=1, label="Target (soft)")
    axes[1, 0].set(title="Linearized voltage response", xlabel="Bus", ylabel="Voltage (p.u.)")
    axes[1, 0].legend(fontsize=8)
    counts = np.count_nonzero(np.abs(np.asarray(paths)) > 1e-6, axis=1)
    axes[1, 1].semilogx(np.asarray(lambdas), counts, "o-", color="#12395b")
    axes[1, 1].set(title="Vectorized regularization sweep", xlabel="Sparsity weight", ylabel="Active inverters", ylim=(-0.3, q.size + .3))
    fig.suptitle("Sparse reactive support | synthetic feeder", fontsize=15, fontweight="bold")
    fig.savefig(output_dir / "inverter_dispatch.png", dpi=180)
    plt.close(fig)
    save_json(output_dir / "inverter_report.json", report)
    return report


if __name__ == "__main__":
    args = parser(__doc__, "results/inverter").parse_args()
    chosen_dtype, device = configure(args)
    with jax.default_device(device):
        run(chosen_dtype, args.output_dir, args.sweeps)

"""Composable differentiable block-coordinate optimization, entirely in JAX."""

from .blocks import Block, index_block, path_block
from .objectives import Reduce, Sum, Term
from .solver import build_solver
from .lasso import LassoResult, lasso_coordinate_descent
from .types import Algorithm, History, Result, SolverState, StepContext, Update
from .optimizers import Adam, DampedNewton, GD, GradientDescent, OptaxAdapter, SGD
from .operators import box, group_l2_prox, l1_box_prox, l1_prox, nonnegative, simplex
from .schedules import constant, cosine, inverse_time

__all__ = [
    "Block", "index_block", "path_block", "Reduce", "Sum", "Term", "build_solver",
    "LassoResult", "lasso_coordinate_descent", "Algorithm", "History", "Result",
    "SolverState", "StepContext", "Update",
    "SGD", "GD", "GradientDescent", "Adam", "DampedNewton", "OptaxAdapter",
    "box", "group_l2_prox", "l1_box_prox", "l1_prox", "nonnegative", "simplex",
    "constant", "cosine", "inverse_time",
]

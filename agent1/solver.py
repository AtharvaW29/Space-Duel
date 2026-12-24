"""Primal-dual solution of a finite two-player zero-sum matrix game."""

import numpy as np
from scipy.optimize import linprog


def solve_minimax(payoff: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the row player's mixed strategy and its guaranteed payoff."""
    payoff = np.asarray(payoff, dtype=np.float64)
    if payoff.ndim != 2 or not payoff.size or not np.isfinite(payoff).all():
        raise ValueError("Payoff must be a nonempty finite matrix")

    rows, columns = payoff.shape
    # Maximize v subject to P.T @ p >= v and sum(p) == 1.
    objective = np.zeros(rows + 1)
    objective[-1] = -1.0
    inequalities = np.column_stack((-payoff.T, np.ones(columns)))
    normalization = np.ones((1, rows + 1))
    normalization[0, -1] = 0.0
    result = linprog(
        objective,
        A_ub=inequalities,
        b_ub=np.zeros(columns),
        A_eq=normalization,
        b_eq=np.ones(1),
        bounds=[(0, None)] * rows + [(None, None)],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Minimax optimization failed: {result.message}")

    policy = np.maximum(result.x[:-1], 0.0)
    policy /= policy.sum()
    opponent = np.maximum(-result.ineqlin.marginals, 0.0)
    opponent /= opponent.sum()

    lower = float(np.min(policy @ payoff))
    upper = float(np.max(payoff @ opponent))
    tolerance = 1e-6 * max(1.0, np.max(np.abs(payoff)))
    if upper - lower > tolerance:
        raise RuntimeError(f"Minimax primal-dual gap is too large: {upper - lower:g}")
    return policy, lower

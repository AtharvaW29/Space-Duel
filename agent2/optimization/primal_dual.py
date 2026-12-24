"""Exact mixed strategies for a two-player zero-sum matrix game."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class GameSolution:
    policy: np.ndarray            # Row probabilities over every action, zero if illegal.
    value: float                  # Payoff the policy guarantees on the legal submatrix.
    gap: float | None = None      # max(Q @ q) - min(Q.T @ p), with diagnostics only.
    opponent: np.ndarray | None = None  # Column probabilities, with diagnostics only.
    fallback: str | None = None   # Why the LP was not used, if it was not.


def pure_maximin(matrix: np.ndarray) -> tuple[int, float]:
    """Row with the best worst case. Non-finite entries count as the worst payoff."""
    finite = np.isfinite(matrix)
    floor = matrix[finite].min() - 1.0 if finite.any() else 0.0
    worst = np.where(finite, matrix, floor).min(axis=1)
    row = int(worst.argmax())
    return row, float(worst[row])


def solve_matrix_game(payoff, row_mask=None, column_mask=None,
                      diagnostics: bool = False) -> GameSolution:
    """Solve max v subject to Q.T @ p >= v, sum(p) = 1, p >= 0 on the legal submatrix.

    If the matrix is not finite or HiGHS does not succeed, the result is the
    legal pure maximin row and `fallback` holds the reason.
    """
    payoff = np.asarray(payoff, dtype=np.float64)
    n_rows, n_columns = payoff.shape
    rows = np.arange(n_rows) if row_mask is None else np.flatnonzero(row_mask)
    columns = np.arange(n_columns) if column_mask is None else np.flatnonzero(column_mask)
    if not len(rows) or not len(columns):
        raise ValueError("Each player needs at least one legal action")
    q = payoff[np.ix_(rows, columns)]

    problem = None
    if not np.isfinite(q).all():
        problem = "non-finite payoff"
    else:
        try:
            result = linprog(
                np.append(np.zeros(len(rows)), -1.0),
                A_ub=np.column_stack((-q.T, np.ones(len(columns)))), b_ub=np.zeros(len(columns)),
                A_eq=np.append(np.ones(len(rows)), 0.0)[None], b_eq=np.ones(1),
                bounds=[(0, None)] * len(rows) + [(None, None)], method="highs",
            )
        except ValueError as error:
            problem = str(error)
        else:
            if not result.success:
                problem = result.message
            else:
                p = np.maximum(result.x[:-1], 0.0)
                if not np.isfinite(p).all() or p.sum() <= 0:
                    problem = "invalid probabilities"

    policy = np.zeros(n_rows)
    if problem is not None:
        row, value = pure_maximin(q)
        policy[rows[row]] = 1.0
        return GameSolution(policy, value, fallback=problem)

    p /= p.sum()
    policy[rows] = p
    value = float((p @ q).min())
    if not diagnostics:
        return GameSolution(policy, value)

    duals = np.maximum(-result.ineqlin.marginals, 0.0)
    opponent = np.zeros(n_columns)
    opponent[columns] = duals / duals.sum()
    gap = float((q @ opponent[columns]).max() - value)
    return GameSolution(policy, value, gap, opponent)

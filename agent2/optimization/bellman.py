"""Minimax Bellman targets, with exact batched game values.

This module needs only NumPy and SciPy so solver processes start cheaply.
"""

from __future__ import annotations

import signal
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from .primal_dual import solve_matrix_game

BLOCK = 32  # Independent games stacked into one block-diagonal LP.


def _solve_block(payoffs):
    """Values of same-size games, from one LP that maximizes their sum."""
    n, m, k = payoffs.shape
    stride = m + 1  # Variables per game: m probabilities, then v.
    data = np.concatenate((-payoffs.transpose(0, 2, 1), np.ones((n, k, 1))), axis=2)
    first = np.arange(n)[:, None, None] * stride
    indices = np.broadcast_to(first + np.arange(stride), (n, k, stride))
    a_ub = csr_matrix((data.ravel(), indices.ravel(), np.arange(n * k + 1) * stride),
                      shape=(n * k, n * stride))
    a_eq = csr_matrix(
        (np.ones(n * m), (first[:, :, 0] + np.arange(m)).ravel(), np.arange(n + 1) * m),
        shape=(n, n * stride))
    cost = np.zeros(n * stride)
    cost[m::stride] = -1.0
    lower = np.zeros(n * stride)
    lower[m::stride] = -np.inf
    result = linprog(cost, A_ub=a_ub, b_ub=np.zeros(n * k), A_eq=a_eq, b_eq=np.ones(n),
                     bounds=np.column_stack((lower, np.full(n * stride, np.inf))), method="highs")
    return result.x[m::stride] if result.success else None


def _solve_chunk(payoffs):
    """Return (values, fallback count) for one block of legal submatrices."""
    if np.isfinite(payoffs).all():
        values = _solve_block(payoffs)
        if values is not None:
            return values, 0
    solutions = [solve_matrix_game(payoff) for payoff in payoffs]
    return (np.array([s.value for s in solutions]),
            sum(s.fallback is not None for s in solutions))


def ignore_interrupts() -> None:
    """Let the parent process handle Ctrl+C and save before exiting."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


class GameValueSolver:
    """Exact masked matrix-game values, optionally spread over processes."""

    def __init__(self, workers: int = 0):
        self.fallbacks = 0
        self._pool = ProcessPoolExecutor(
            workers, get_context("spawn"), initializer=ignore_interrupts) if workers else None

    def __call__(self, payoffs, row_masks, column_masks) -> np.ndarray:
        payoffs = np.asarray(payoffs, dtype=np.float64)
        row_masks, column_masks = np.asarray(row_masks, bool), np.asarray(column_masks, bool)
        values = np.zeros(len(payoffs))
        if not len(payoffs):
            return values
        # Games with the same legal actions share a shape, so slice them together.
        jobs, positions = [], []
        masks = np.concatenate((row_masks, column_masks), axis=1)
        patterns, group = np.unique(masks, axis=0, return_inverse=True)
        for number, pattern in enumerate(patterns):
            rows, columns = np.split(pattern, [row_masks.shape[1]])
            members = np.flatnonzero(group.ravel() == number)
            legal = payoffs[members][:, rows][:, :, columns]
            # A pure saddle point needs no LP: both players' pure guarantees agree.
            lower, upper = legal.min(2).max(1), legal.max(1).min(1)
            saddle = lower == upper
            values[members[saddle]] = lower[saddle]
            legal, members = legal[~saddle], members[~saddle]
            for start in range(0, len(members), BLOCK):
                jobs.append(legal[start:start + BLOCK])
                positions.append(members[start:start + BLOCK])

        run = self._pool.map if self._pool and len(jobs) > 1 else map
        for position, (solved, fallbacks) in zip(positions, run(_solve_chunk, jobs)):
            values[position] = solved
            self.fallbacks += fallbacks
        return values

    def close(self) -> None:
        if self._pool:
            self._pool.shutdown(cancel_futures=True)


def bellman_targets(rewards, terminal, next_values, gamma: float) -> np.ndarray:
    """y = r + gamma * val(next), or y = r at any engine-terminal outcome."""
    return np.where(terminal, rewards, rewards + gamma * np.asarray(next_values))

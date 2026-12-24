"""Joint-action indexing and fire masks shared by every policy."""

from __future__ import annotations

from operator import index

import numpy as np

N_MOVES = 9
N_ACTIONS = 2 * N_MOVES  # Even indices hold fire, odd indices fire.

_ALL_LEGAL = np.ones(N_ACTIONS, dtype=bool)
_HOLD_FIRE = np.arange(N_ACTIONS) % 2 == 0
_ALL_LEGAL.setflags(write=False)
_HOLD_FIRE.setflags(write=False)


def encode_action(move_id: int, fire: bool) -> int:
    """Map an engine action to its matrix index."""
    move_id = index(move_id)
    if not 0 <= move_id < N_MOVES:
        raise ValueError(f"Move ID must be in 0..{N_MOVES - 1}")
    return 2 * move_id + int(bool(fire))


def decode_action(action: int) -> tuple[int, bool]:
    """Map a matrix index back to an engine action of builtin types."""
    action = index(action)
    if not 0 <= action < N_ACTIONS:
        raise ValueError(f"Action index must be in 0..{N_ACTIONS - 1}")
    return action // 2, bool(action % 2)


def legal_mask(can_fire: bool | None) -> np.ndarray:
    """Mask fire only when it is known to be unavailable. All moves stay legal."""
    return _ALL_LEGAL if can_fire is None or can_fire else _HOLD_FIRE


def observed_masks(obs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (own, opponent) masks from one pilot observation."""
    return legal_mask(obs["agent"].get("can_fire")), legal_mask(obs["opponent"].get("can_fire"))


def canonical_action(move_id: int, fire: bool, can_fire: bool | None) -> int:
    """Index of the executed action, folding a trigger pull that cannot fire into a hold."""
    return encode_action(move_id, fire and (can_fire is None or can_fire))

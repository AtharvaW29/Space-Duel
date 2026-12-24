"""Judge entry point for the trained Space Duel agent.

Place duel-agent.pt (or duel_agent.pt) beside this module, or pass its path
explicitly to load_agent(). The arena provides one pilot observation per
act() call and calls reset() before each game. Requires torch, numpy and scipy.
"""

from __future__ import annotations

from collections import deque
from math import ceil
from operator import index
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog
from torch import nn

# Training-time game constants from game_engine.py. The model's input lengths
# and normalization use these values, even when the file is loaded on its own.
FPS = 90
WIDTH, HEIGHT = 150, 100
SHIP_W, BULLET_W = 5.625, 1.25
BULLET_STEP, COOLDOWN = 1, FPS // 2
COOLDOWN_S, RELOAD_S = COOLDOWN / FPS, 5.0
HP, MAG, RESERVE = 10, 30, 60
N_MOVES = 9
ROUND_SECONDS = 100.0

ACTION_COUNT = 2 * N_MOVES
GRID_SHAPE = (4, 20, 30)
MAX_BULLETS_PER_SIDE = ceil((WIDTH + BULLET_W) / (BULLET_STEP * COOLDOWN))
NUMERICAL_SIZE = 2 * 12 + 1 + 2 * MAX_BULLETS_PER_SIDE * 3

DEFAULT_CHECKPOINT = Path(__file__).resolve().with_name("duel-agent.pt")
TRAINER_CHECKPOINT = DEFAULT_CHECKPOINT.with_name("duel_agent.pt")


def legal_actions(can_fire: bool) -> np.ndarray:
    """Return IDs in engine move order, with even IDs denoting no fire."""
    return np.arange(0, ACTION_COUNT, 1 if can_fire else 2, dtype=np.int64)


def decode_action(action_id: int) -> tuple[int, bool]:
    """Convert a joint-matrix row or column ID to an engine action."""
    action_id = index(action_id)
    if not 0 <= action_id < ACTION_COUNT:
        raise ValueError(f"Action ID must be in 0..{ACTION_COUNT - 1}")
    move, fire = divmod(action_id, 2)
    return move, bool(fire)


def encode_observation(observation: dict) -> tuple[np.ndarray, np.ndarray]:
    """Normalize features and rasterize entities with the observer on the left."""
    own = observation["agent"]
    opponent = observation["opponent"]
    mirrored = own["color"] == "red"
    numerical = []
    spatial = np.zeros(GRID_SHAPE, dtype=np.float32)
    _, height, width = GRID_SHAPE

    def position(entity: dict, entity_width: float) -> tuple[float, float]:
        x, y = entity["position_m"]
        if mirrored:
            x = WIDTH - x - entity_width
        return x / WIDTH, y / HEIGHT

    def mark(channel: int, x: float, y: float) -> None:
        row = min(height - 1, max(0, int(y * height)))
        column = min(width - 1, max(0, int(x * width)))
        spatial[channel, row, column] = 1.0

    for channel, ship in enumerate((own, opponent)):
        x, y = position(ship, SHIP_W)
        vx, vy = ship["velocity_mps"]
        mark(channel, x, y)
        numerical.extend((
            x, y, (-vx if mirrored else vx) / FPS, vy / FPS,
            ship["hp"] / HP, ship["double_damage"],
            ship["ammo_in_magazine"] / MAG, ship["reserve_ammo"] / RESERVE,
            ship["total_ammo"] / (MAG + RESERVE),
            ship["cooldown_remaining_s"] / COOLDOWN_S,
            ship["reload_remaining_s"] / RELOAD_S,
            ship["can_fire"],
        ))
    numerical.append(observation["time_remaining_s"] / ROUND_SECONDS)

    bullet_positions = ([], [])
    for bullet in observation["bullets"]:
        side = int(bullet["owner"] != own["color"])
        x, y = position(bullet, BULLET_W)
        mark(2 + side, x, y)
        bullet_positions[side].append((x, y, 1.0))
    for positions in bullet_positions:
        # The engine lists each owner's projectiles from oldest to newest.
        for item in positions[:MAX_BULLETS_PER_SIDE]:
            numerical.extend(item)
        numerical.extend([0.0] * (3 * max(0, MAX_BULLETS_PER_SIDE - len(positions))))

    return np.asarray(numerical, dtype=np.float32), spatial


def history_window(history, history_steps: int) -> tuple[np.ndarray, int]:
    """Keep the newest observations in chronological order, then zero-pad."""
    if history_steps < 1:
        raise ValueError("history_steps must be at least 1")
    recent = list(history)[-history_steps:]
    length = len(recent)
    window = np.zeros((history_steps, NUMERICAL_SIZE), dtype=np.float32)
    if length:
        window[:length] = recent
    return window, length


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


class DuelNetwork(nn.Module):
    """Predict the joint-action table and a scalar continuation value."""

    def __init__(self):
        super().__init__()
        self.numerical_encoder = nn.Sequential(
            nn.Linear(NUMERICAL_SIZE, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(GRID_SHAPE[0], 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.GELU(),
        )
        self.temporal_encoder = nn.GRU(NUMERICAL_SIZE, 64, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(3 * 64, 128), nn.GELU())
        self.q_head = nn.Linear(128, ACTION_COUNT * ACTION_COUNT)
        self.value_head = nn.Linear(128, 1)

    def forward(
        self,
        numerical: torch.Tensor,
        spatial: torch.Tensor,
        history: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode right-padded histories, with one or more valid rows per sample."""
        history_states, _ = self.temporal_encoder(history)
        batch_indices = torch.arange(history.size(0), device=history.device)
        history_features = history_states[batch_indices, lengths.to(history.device) - 1]
        features = self.fusion(torch.cat((
            self.numerical_encoder(numerical),
            self.spatial_encoder(spatial),
            history_features,
        ), dim=-1))
        q = self.q_head(features).reshape(-1, ACTION_COUNT, ACTION_COUNT)
        return q, self.value_head(features).squeeze(-1)


class DuelAgent:
    """Consume pilot observations and return (move_id, fire) actions."""

    name = "Duel Agent"

    def __init__(
        self,
        model: DuelNetwork,
        history_steps: int = 25,
        seed: int | None = None,
        device: str | torch.device = "cpu",
    ):
        if history_steps < 1:
            raise ValueError("history_steps must be at least 1")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.history_steps = history_steps
        self._history: deque[np.ndarray] = deque(maxlen=history_steps)
        self._rng = np.random.default_rng(seed)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
        seed: int | None = None,
    ) -> DuelAgent:
        """Load the model and its training-time history length."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model = DuelNetwork()
        model.load_state_dict(payload["model_state_dict"])
        return cls(model, history_steps=payload["history_steps"], seed=seed, device=device)

    def reset(self) -> None:
        """Clear the history before a new round."""
        self._history.clear()

    @torch.inference_mode()
    def act(self, observation: dict) -> tuple[int, bool]:
        numerical, spatial = encode_observation(observation)
        self._history.append(numerical)
        history, length = history_window(list(self._history), self.history_steps)
        q, _ = self.model(
            torch.as_tensor(numerical[None], device=self.device),
            torch.as_tensor(spatial[None], device=self.device),
            torch.as_tensor(history[None, :length], device=self.device),
            torch.tensor([length], device=self.device),
        )
        own_ids = legal_actions(observation["agent"]["can_fire"])
        opponent_ids = legal_actions(observation["opponent"]["can_fire"])
        matrix = q[0].cpu().numpy()[np.ix_(own_ids, opponent_ids)]
        policy, _ = solve_minimax(matrix)
        return decode_action(int(self._rng.choice(own_ids, p=policy)))

    __call__ = act


def load_agent(
    weights_path: str | Path | None = None,
    *,
    device: str | torch.device = "cpu",
    seed: int | None = None,
    **_kwargs,
) -> DuelAgent:
    """Load a checkpoint produced by agent1.run and return an arena-ready policy."""
    if weights_path is None:
        checkpoint = DEFAULT_CHECKPOINT if DEFAULT_CHECKPOINT.is_file() else TRAINER_CHECKPOINT
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Place {DEFAULT_CHECKPOINT.name} or {TRAINER_CHECKPOINT.name} beside "
                f"{Path(__file__).name}, or pass weights_path to load_agent()."
            )
    else:
        checkpoint = Path(weights_path).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Duel agent checkpoint not found: {checkpoint}")

    return DuelAgent.from_checkpoint(checkpoint, device=device, seed=seed)

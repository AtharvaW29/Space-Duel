"""Episode-local sequence replay for recurrent training."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from ..core.action_mask import N_ACTIONS, legal_mask
from ..core.state_encoder import GRID_SHAPE, NUMERICAL_SIZE

_CELLS = int(np.prod(GRID_SHAPE))


@dataclass
class Episode:
    """One seat of one match: T transitions and T + 1 observations."""

    numerical: np.ndarray    # (T + 1, NUMERICAL_SIZE) float32
    grids: np.ndarray        # (T + 1, _CELLS / 8) bit-packed occupancy
    can_fire: np.ndarray     # (T + 1, 2) own and opponent fire flags
    actions: np.ndarray      # (T, 2) own and opponent matrix indices
    components: np.ndarray   # (T, 4) reward components

    def __len__(self):
        return len(self.actions)

    @classmethod
    def from_lists(cls, inputs, can_fire, actions, components):
        numerical, grids = zip(*inputs)
        return cls(np.stack(numerical), np.packbits(np.stack(grids).reshape(len(grids), -1), axis=1),
                   np.array(can_fire, dtype=bool), np.array(actions, dtype=np.uint8),
                   np.stack(components))


@dataclass
class Batch:
    """Arrays are (batch, time, ...). Observations run one step past the actions."""

    numerical: np.ndarray
    grids: np.ndarray
    own_masks: np.ndarray
    opponent_masks: np.ndarray
    actions: np.ndarray
    components: np.ndarray
    terminal: np.ndarray
    train: np.ndarray  # False for burn-in and padding.


class SequenceReplay:
    def __init__(self, capacity: int, sequence_length: int, burn_in: int, event_share: float):
        self.capacity, self.length, self.burn_in = capacity, sequence_length, burn_in
        self.event_share = event_share
        self.episodes: deque[Episode] = deque()
        self._events: deque[np.ndarray] = deque()
        self.size = 0

    def add(self, episode: Episode) -> None:
        self.episodes.append(episode)
        # The final transition always counts, so draws are represented too.
        eventful = episode.components[:, :3].any(1)
        eventful[-1] = True
        self._events.append(np.flatnonzero(eventful))
        self.size += len(episode)
        while self.size > self.capacity and len(self.episodes) > 1:
            self.size -= len(self.episodes.popleft())
            self._events.popleft()

    def sample(self, batch_size: int, rng: np.random.Generator) -> Batch:
        lengths = np.array([len(episode) for episode in self.episodes])
        picks = rng.choice(len(lengths), size=batch_size, p=lengths / lengths.sum())
        windows = []
        for pick in picks:
            last_start = max(0, lengths[pick] - self.length)
            if rng.random() < self.event_share:
                event = rng.choice(self._events[pick])
                start = int(np.clip(event - rng.integers(self.length), 0, last_start))
            else:
                start = int(rng.integers(last_start + 1))
            windows.append((self.episodes[pick], start))
        return self.collate(windows)

    def collate(self, windows) -> Batch:
        """Left-align [burn-in | train | padding] windows that never cross a match."""
        steps = self.burn_in + self.length
        n = len(windows)
        numerical = np.zeros((n, steps + 1, NUMERICAL_SIZE), np.float32)
        packed = np.zeros((n, steps + 1, _CELLS // 8), np.uint8)
        can_fire = np.ones((n, steps + 1, 2), bool)
        actions = np.zeros((n, steps, 2), np.int64)
        components = np.zeros((n, steps, 4), np.float32)
        terminal, train = np.zeros((n, steps), bool), np.zeros((n, steps), bool)
        for row, (episode, start) in enumerate(windows):
            context = max(0, start - self.burn_in)
            stop = min(len(episode), start + self.length)
            count = stop - context
            observed = slice(context, stop + 1)
            numerical[row, :count + 1] = episode.numerical[observed]
            packed[row, :count + 1] = episode.grids[observed]
            can_fire[row, :count + 1] = episode.can_fire[observed]
            actions[row, :count] = episode.actions[context:stop]
            components[row, :count] = episode.components[context:stop]
            terminal[row, count - 1] = stop == len(episode)
            train[row, start - context:count] = True
        masks = np.stack((legal_mask(False), legal_mask(True)))[can_fire.astype(int)]
        grids = np.unpackbits(packed, axis=-1).reshape(n, steps + 1, *GRID_SHAPE)
        assert masks.shape[-1] == N_ACTIONS
        return Batch(numerical, grids, masks[:, :, 0], masks[:, :, 1],
                     actions, components, terminal, train)

    def save(self, path: Path) -> None:
        """Write every stored episode, so a resumed run samples the same data."""
        arrays = {f.name: np.concatenate([getattr(e, f.name) for e in self.episodes])
                  for f in fields(Episode)}
        temporary = path.with_name("writing-" + path.name)
        np.savez(temporary, lengths=[len(e) for e in self.episodes], **arrays)
        temporary.replace(path)

    def load(self, path: Path) -> None:
        with np.load(path) as data:
            arrays = {f.name: data[f.name] for f in fields(Episode)}
            lengths = data["lengths"]
        step = frame = 0
        for length in lengths.tolist():
            frames, steps = slice(frame, frame + length + 1), slice(step, step + length)
            self.add(Episode(*(arrays[name][frames].copy()
                               for name in ("numerical", "grids", "can_fire")),
                             *(arrays[name][steps].copy() for name in ("actions", "components"))))
            frame += length + 1
            step += length

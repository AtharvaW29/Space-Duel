"""Atomic checkpoint files and cached network loading."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch

from ..models.aggregate_agent import AggregateNetwork


def save_atomic(payload: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    return path


def load_payload(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def cpu_state(network) -> dict:
    return {name: value.detach().cpu().clone() for name, value in network.state_dict().items()}


@lru_cache(maxsize=16)
def load_network(path: str) -> AggregateNetwork:
    """Load frozen weights once per process. Agents keep their own recurrent state."""
    network = AggregateNetwork()
    network.load_state_dict(load_payload(path)["network"])
    return network.eval().requires_grad_(False)

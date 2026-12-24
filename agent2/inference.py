"""Judge entry point for the Space Duel aggregate agent.

    agent = load_agent()
    agent.reset()                      # before every round
    move_id, fire = agent.act(obs)     # one pilot observation per decision

Keep duel-agent.pt beside this file, or pass weights_path. Needs torch, numpy
and scipy.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import torch

DEFAULT_WEIGHTS = Path(__file__).resolve().with_name("duel-agent.pt")


def _package() -> str:
    """Name of the package holding this file, registering it if loaded by path."""
    if __package__:
        return __package__
    name = "_space_duel_agent2"
    if name not in sys.modules:
        folder = DEFAULT_WEIGHTS.parent
        spec = importlib.util.spec_from_file_location(
            name, folder / "__init__.py", submodule_search_locations=[str(folder)])
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return name


_aggregate = importlib.import_module(".models.aggregate_agent", _package())
_encoder = importlib.import_module(".core.state_encoder", _package())


class DuelAgent(_aggregate.AggregateAgent):
    """Runs each decision on one thread, which is fastest for a network this small.

    The caller's thread setting is restored after every decision.
    """

    def act(self, obs):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return super().act(obs)
        finally:
            torch.set_num_threads(threads)


def load_agent(weights_path=None, *, device="cpu", seed=None, policy=None, **_kwargs):
    """Return an agent with name, reset() and act(obs) -> (move_id, fire)."""
    path = DEFAULT_WEIGHTS if weights_path is None else Path(weights_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Agent weights not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    network = _aggregate.AggregateNetwork()
    network.load_state_dict(payload["network"])
    network.requires_grad_(False)
    return DuelAgent(
        network, _encoder.GameSpec(**payload["spec"]),
        policy=policy or payload.get("policy", "aggregate"), seed=seed, device=device)

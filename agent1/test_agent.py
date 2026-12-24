"""Headless smoke tests. Run from the game root with python -m unittest agent1.test_agent."""

import importlib.util
import unittest

import numpy as np

from game_engine import FPS, MAX_STEPS, N_MOVES, ROUND_TICKS

from .solver import solve_minimax
from .utils import AgentDuel, RandomAgent, encode_observation


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for model tests")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous_threads)

    def test_completes_a_round_against_random_opponent(self):
        import torch

        from .agent import DuelAgent, DuelNetwork

        # Seed initialization and policy sampling for repeatable smoke tests.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            agent = DuelAgent(DuelNetwork(), history_steps=25, seed=17)
        opponent = RandomAgent(seed=41)
        env = AgentDuel()

        for agent_side in (0, 1):
            with self.subTest(agent_side=agent_side):
                agent.reset()
                policies = (agent, opponent) if agent_side == 0 else (opponent, agent)
                observations = env.reset()
                for _ in range(MAX_STEPS):
                    actions = []
                    for policy, observation in zip(policies, observations):
                        move_id, fire = policy.act(observation)
                        self.assertIn(move_id, range(N_MOVES))
                        self.assertIsInstance(fire, bool)
                        self.assertTrue(not fire or observation["agent"]["can_fire"])
                        actions.append((move_id, fire))
                    observations, _, done = env.step(*actions)
                    if done:
                        break

                self.assertTrue(env.done)
                self.assertIn(env.winner, {"yellow", "red", "draw"})
                self.assertIn(env.reason, {"knockout", "timeout", "ammo"})
                for observation in observations:
                    self.assertEqual(observation["winner"], env.winner)
                    self.assertEqual(observation["reason"], env.reason)
                    self.assertFalse(observation["agent"]["can_fire"])

    def test_bellman_backup_bootstraps_only_nonterminal_transitions(self):
        import torch

        from .agent import DuelNetwork
        from .run import GAMMA, ReplayState, bellman_backup

        model = DuelNetwork()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.value_head.bias.fill_(0.25)

        env = AgentDuel()
        observation = env.observations()[0]
        numerical, _ = encode_observation(observation)
        _, payoff, value = bellman_backup(
            ReplayState(env, 0, (numerical,)), observation, model, 25, "cpu"
        )
        np.testing.assert_allclose(payoff, 0.25 * GAMMA)
        self.assertAlmostEqual(value, 0.25 * GAMMA)
        self.assertEqual(env.tick, 0)

        env.tick = ROUND_TICKS - 1
        env.yellow.hp -= 1
        observation = env.observations()[1]
        numerical, _ = encode_observation(observation)
        _, payoff, value = bellman_backup(
            ReplayState(env, 1, (numerical,)), observation, model, 25, "cpu"
        )
        np.testing.assert_allclose(payoff, 1.0)
        self.assertAlmostEqual(value, 1.0)


class EngineAndSolverTests(unittest.TestCase):
    def test_observations_and_forward_simulation(self):
        env = AgentDuel()
        before = env.reset()
        branch = env.fork()
        actions = ((1, True), (3, False))
        simulated = branch.step(*actions)
        self.assertEqual(env.observations(), before)
        self.assertEqual(env.step(*actions), simulated)

        observations, _, _ = simulated
        self.assertEqual(observations[0]["agent"]["velocity_mps"], (FPS, 0.0))
        self.assertEqual(observations[1]["agent"]["velocity_mps"], (0.0, -FPS))
        self.assertEqual(observations[0]["bullets"][0]["owner"], "yellow")
        self.assertIsNot(observations[0]["bullets"], observations[1]["bullets"])
        self.assertIsNot(observations[0]["bullets"][0], observations[1]["bullets"][0])

    def test_minimax_mixes_matching_pennies(self):
        payoff = np.array([[1.0, -1.0], [-1.0, 1.0]])
        probabilities, value = solve_minimax(payoff)
        np.testing.assert_allclose(probabilities, [0.5, 0.5], atol=1e-8)
        self.assertAlmostEqual(value, 0.0)


if __name__ == "__main__":
    unittest.main()

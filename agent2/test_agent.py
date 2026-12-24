"""Focused tests. Run from the repository root: python -m unittest agent2.test_agent"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import game_engine as engine

from .config import TrainConfig, expert_scales
from .core.action_mask import (N_ACTIONS, canonical_action, decode_action, encode_action,
                               legal_mask, observed_masks)
from .core.env_adapter import HeadlessDuel, engine_spec, make_env
from .core.rewards import reward_components, ship_status
from .core.state_encoder import GRID_SHAPE, NUMERICAL_SIZE, StateEncoder
from .models.aggregate_agent import AggregateAgent, AggregateNetwork
from .optimization.bellman import GameValueSolver, bellman_targets
from .optimization.lagrangian import AmmoBudget
from .optimization.primal_dual import solve_matrix_game
from .train import export_weights, write_bundle
from .training.checkpoints import cpu_state, load_payload, save_atomic
from .training.expert_trainer import ExpertTrainer
from .training.aggregate_trainer import AggregateTrainer
from .training.opponent_league import HELD_OUT_POOL, TRAINING_POOL
from .training.replay_buffer import Episode, SequenceReplay
from .training.rollout_worker import MatchTask, play_match

SPEC = engine_spec()


def setUpModule():
    torch.set_num_threads(2)
    torch.manual_seed(0)


def fake_episode(steps, first=0.0):
    numerical = np.zeros((steps + 1, NUMERICAL_SIZE), np.float32)
    numerical[:, 0] = first + np.arange(steps + 1)
    components = np.zeros((steps, 4), np.float32)
    components[-1, 0] = 1.0
    return Episode(numerical, np.zeros((steps + 1, int(np.prod(GRID_SHAPE)) // 8), np.uint8),
                   np.ones((steps + 1, 2), bool), np.zeros((steps, 2), np.uint8), components)


class ActionTests(unittest.TestCase):
    def test_mapping_is_reversible_and_uses_builtin_types(self):
        for action in range(N_ACTIONS):
            move, fire = decode_action(np.int64(action))
            self.assertIs(type(move), int)
            self.assertIs(type(fire), bool)
            self.assertEqual(encode_action(move, fire), action)
        for bad in (-1, N_ACTIONS):
            with self.assertRaises(ValueError):
                decode_action(bad)

    def test_masks_drop_fire_only_when_known_unavailable(self):
        self.assertTrue(legal_mask(True).all())
        self.assertTrue(legal_mask(None).all())
        self.assertEqual(np.flatnonzero(legal_mask(False)).tolist(), list(range(0, 18, 2)))
        self.assertEqual(canonical_action(3, True, False), 6)
        self.assertEqual(canonical_action(3, True, True), 7)

    def test_flag_covers_cooldown_expiring_during_the_decision(self):
        env = make_env()
        env.reset()
        obs, _, _ = env.step((0, True), (0, False))
        self.assertFalse(obs[0]["agent"]["can_fire"])
        while env.yellow.next_shot > env.tick + engine.REPEAT:
            obs, _, _ = env.step((0, False), (0, False))
        self.assertGreater(obs[0]["agent"]["cooldown_remaining_s"], 0)
        own, other = observed_masks(obs[0])
        self.assertTrue(own.all() and other.all())
        loaded = env.yellow.loaded
        env.step((0, True), (0, False))
        self.assertEqual(env.yellow.loaded, loaded - 1)


class ObservationTests(unittest.TestCase):
    def test_adapter_overrides_only_observations(self):
        self.assertEqual([n for n in vars(HeadlessDuel) if not n.startswith("__")],
                         ["observations"])

    def test_mirrored_states_look_identical_from_both_seats(self):
        env = make_env()
        env.reset()
        env.red.x = engine.WIDTH - env.yellow.x - engine.SHIP_W
        encoders = StateEncoder(SPEC), StateEncoder(SPEC)
        obs = env.observations()
        rng = np.random.default_rng(3)
        for _ in range(40):
            for a, b in zip(encoders[0].encode(obs[0]), encoders[1].encode(obs[1])):
                np.testing.assert_allclose(a, b, atol=1e-5)
            # The same pilot-local action must mirror in world space.
            action = (int(rng.integers(9)), bool(rng.integers(2)))
            obs, _, done = env.step(action, action)
            if done:
                break

    def test_velocity_comes_from_positions_in_the_pilot_frame(self):
        env = make_env()
        obs = env.reset()
        for seat in (0, 1):
            encoder = StateEncoder(SPEC)
            obs = env.reset()
            encoder.encode(obs[seat])
            obs, _, _ = env.step((1, False), (1, False))
            numerical, _ = encoder.encode(obs[seat])
            self.assertAlmostEqual(float(numerical[2]), 1.0, places=5)    # Own forward.
            self.assertAlmostEqual(float(numerical[14]), -1.0, places=5)  # Enemy closing in.

    def test_bullet_channels_follow_ownership(self):
        env = make_env()
        env.reset()
        obs, _, _ = env.step((0, False), (0, True))
        for seat, channel in ((0, 3), (1, 2)):
            _, grid = StateEncoder(SPEC).encode(obs[seat])
            self.assertEqual(grid.shape, GRID_SHAPE)
            self.assertTrue(grid[channel].any())
            self.assertFalse(grid[5 - channel].any())


class RewardTests(unittest.TestCase):
    def test_perspective_and_shot_accounting(self):
        before, after = ((10, 90), (2, 80)), ((9, 89), (0, 80))
        yellow = reward_components(before, after, "yellow", 0, SPEC)
        red = reward_components(before, after, "yellow", 1, SPEC)
        np.testing.assert_allclose(yellow, (1, 0.2, 0.1, 1 / 90), rtol=1e-6)
        np.testing.assert_allclose(red, (-1, 0.1, 0.2, 0), rtol=1e-6)
        self.assertEqual(reward_components(before, after, "draw", 1, SPEC)[0], 0)

    def test_automatic_reload_costs_nothing(self):
        env = make_env()
        env.reset()
        env.yellow.loaded, env.yellow.reserve, env.yellow.reload_at = 0, 60, 3
        before = ship_status(env)
        env.step((0, False), (0, False))
        self.assertEqual((env.yellow.loaded, env.yellow.reserve), (30, 30))
        self.assertEqual(reward_components(before, ship_status(env), None, 0, SPEC)[3], 0)


class SolverTests(unittest.TestCase):
    def test_known_mixed_strategy_with_duality_gap(self):
        payoff = np.array([[3.0, -1.0], [-2.0, 1.0]])
        solution = solve_matrix_game(payoff, diagnostics=True)
        np.testing.assert_allclose(solution.policy, (3 / 7, 4 / 7), atol=1e-9)
        np.testing.assert_allclose(solution.opponent, (2 / 7, 5 / 7), atol=1e-9)
        self.assertAlmostEqual(solution.value, 1 / 7)
        self.assertLess(abs(solution.gap), 1e-9)

    def test_illegal_actions_are_ignored(self):
        payoff = np.full((18, 18), -5.0)
        payoff[1::2] = 100.0            # Tempting but illegal rows.
        payoff[:, 1::2] = -100.0        # Threatening but illegal columns.
        payoff[4, ::2] = 2.0
        mask = legal_mask(False)
        solution = solve_matrix_game(payoff, mask, mask)
        self.assertAlmostEqual(solution.value, 2.0)
        self.assertAlmostEqual(solution.policy[4], 1.0)
        self.assertEqual(solution.policy.shape, (18,))

    def test_invalid_payoffs_fall_back_to_a_legal_maximin_row(self):
        payoff = np.zeros((18, 18))
        payoff[3] = 9.0   # Illegal row.
        payoff[6] = 1.0
        payoff[8, 0] = np.nan
        solution = solve_matrix_game(payoff, legal_mask(False), legal_mask(True))
        self.assertIsNotNone(solution.fallback)
        self.assertEqual(int(solution.policy.argmax()), 6)

    def test_batched_values_match_single_solves(self):
        rng = np.random.default_rng(5)
        payoffs = rng.normal(size=(70, 18, 18))
        rows, columns = (np.stack([legal_mask(bool(f)) for f in rng.integers(2, size=70)])
                         for _ in range(2))
        expected = [solve_matrix_game(*game).value for game in zip(payoffs, rows, columns)]
        np.testing.assert_allclose(GameValueSolver()(payoffs, rows, columns), expected, atol=1e-8)


class BellmanTests(unittest.TestCase):
    def test_terminal_targets_never_bootstrap(self):
        targets = bellman_targets(np.array([0.5, -1.0]), np.array([False, True]),
                                  np.array([2.0, 100.0]), 0.9)
        np.testing.assert_allclose(targets, (2.3, -1.0))

    def test_timeout_and_ammo_endings_are_terminal(self):
        network = AggregateNetwork()
        for prepare, reason in (
                (lambda env: setattr(env, "tick", engine.ROUND_TICKS - 3), "timeout"),
                (lambda env: [setattr(s, n, 0) for s in (env.yellow, env.red)
                              for n in ("loaded", "reserve")], "ammo")):
            env = make_env()
            env.reset()
            prepare(env)
            env.yellow.hp -= 1
            before = ship_status(env)
            _, _, done = env.step((0, False), (0, False))
            self.assertTrue(done)
            self.assertEqual(env.reason, reason)
            self.assertEqual(reward_components(before, ship_status(env), env.winner, 1, SPEC)[0], 1)
        del network

    def test_replay_windows_stay_inside_one_match(self):
        replay = SequenceReplay(1000, sequence_length=25, burn_in=10, event_share=0.5)
        replay.add(fake_episode(12))
        replay.add(fake_episode(80, first=1000.0))
        long = replay.episodes[1]
        batch = replay.collate([(replay.episodes[0], 0), (long, 30), (long, 55)])
        self.assertEqual(batch.train.sum(1).tolist(), [12, 25, 25])
        self.assertTrue(batch.train[0, :12].all())             # No burn-in at match start.
        self.assertFalse(batch.train[1, :10].any())            # Burn-in is excluded.
        self.assertEqual(batch.numerical[1, 10, 0], 1030.0)
        self.assertTrue(batch.terminal[0, 11] and batch.terminal[2, 34])
        self.assertEqual(batch.terminal.sum(), 2)
        sampled = replay.sample(64, np.random.default_rng(0))
        self.assertTrue((sampled.train.sum(1) > 0).all())


class RecurrentTests(unittest.TestCase):
    def test_reset_clears_memory_and_steps_match_sequences(self):
        network = AggregateNetwork()
        agent = AggregateAgent(network, SPEC, seed=0)
        env = make_env()
        observations = [env.reset()[0]]
        for _ in range(5):
            observations.append(env.step((4, True), (3, True))[0][0])

        def play():
            agent.reset()
            inputs = []
            for obs in observations:
                agent.act(obs)
                inputs.append(agent.last_inputs)
            return agent._hidden.clone(), inputs

        first, inputs = play()
        second, _ = play()
        torch.testing.assert_close(first, second)
        numerical, grids = (torch.from_numpy(np.stack(part))[None] for part in zip(*inputs))
        with torch.no_grad():
            sequence = network(numerical, grids)
        torch.testing.assert_close(sequence.hidden, first, atol=1e-5, rtol=1e-4)
        agent.reset()
        self.assertIsNone(agent._hidden)

    def test_complete_rounds_from_both_seats(self):
        network = AggregateNetwork().eval()
        for seat in (0, 1):
            result = play_match(network, MatchTask(
                "aggregate", TRAINING_POOL[1], seat, (9, seat), epsilon=0.3, explore_hold=4,
                record=2), diagnostics=True)
            learner, other = result.episodes
            self.assertEqual(len(learner), result.decisions)
            self.assertEqual(len(learner.numerical), result.decisions + 1)
            np.testing.assert_array_equal(learner.actions, other.actions[:, ::-1])
            np.testing.assert_allclose(learner.components[:, 0], -other.components[:, 0])
            self.assertEqual(learner.components[-1, 0], result.outcome)
            self.assertAlmostEqual(learner.components[:, 1].sum() * SPEC.hp, result.dealt, places=4)
            self.assertAlmostEqual(
                learner.components[:, 3].sum() * SPEC.total_ammo, result.fired, places=3)
            illegal = (learner.actions % 2 == 1) & ~learner.can_fire[:-1]
            self.assertFalse(illegal.any())
            self.assertEqual(result.fallbacks, 0)
            self.assertLess(result.max_gap, 1e-6)


class PipelineTests(unittest.TestCase):
    def test_held_out_opponents_are_disjoint_from_training(self):
        seen = {(o.family, repr(o.params)) for o in TRAINING_POOL}
        self.assertFalse(seen & {(o.family, repr(o.params)) for o in HELD_OUT_POOL})

    def test_ammo_multiplier_rises_only_when_enabled(self):
        budget = AmmoBudget(0.5, 0.1, 1.0)
        self.assertEqual(budget.update(1.0), 0)
        budget.enabled = True
        self.assertAlmostEqual(budget.update(1.0), 0.05)
        self.assertEqual(budget.update(-9.0), 0)

    def test_train_resume_export_and_isolated_load(self):
        torch.manual_seed(1)
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            config = TrainConfig().override(dict(
                expert_games=1, aggregate_games=1, warmup_decisions=100, batch_sequences=2,
                decisions_per_update=400, snapshot_every=1, checkpoint_every=2))
            common = dict(run_dir=run, device="cpu", workers=0, solver_workers=0)
            trainer = ExpertTrainer(config, AggregateNetwork(expert_scales(config)), **common)
            before = cpu_state(trainer.network)
            trainer.run()
            self.assertEqual(trainer.counts, {"defense": 1, "offense": 1, "strategy": 1})
            self.assertGreater(trainer.updates, 0)
            self.assertFalse(torch.equal(before["backbone.gru.gru.weight_hh_l0"],
                                         trainer.network.state_dict()["backbone.gru.gru.weight_hh_l0"].cpu()))

            resumed = ExpertTrainer(config, AggregateNetwork(), **common)
            resumed.restore()
            for name, value in cpu_state(trainer.network).items():
                torch.testing.assert_close(value, cpu_state(resumed.network)[name])
            self.assertEqual((resumed.games, resumed.updates, resumed.replay.size),
                             (trainer.games, trainer.updates, trainer.replay.size))
            generator = trainer.rng.bit_generator.state
            self.assertEqual(resumed.rng.bit_generator.state, generator)

            # Even a very short match must pay for at least one gate update.
            config = config.override(dict(decisions_per_update=25, warmup_decisions=1))
            gate = AggregateTrainer(config, trainer.network, **common)
            gate.enlist_experts()
            experts = cpu_state(trainer.network)
            gate.run()
            self.assertGreater(gate.updates, 0)
            after = cpu_state(gate.network)
            self.assertTrue(all(torch.equal(experts[n], after[n]) for n in after
                                if not n.startswith("gate.")))
            self.assertFalse(all(torch.equal(experts[n], after[n]) for n in after
                                 if n.startswith("gate.")))

            weights = export_weights(run / "aggregate.pt", run / "duel-agent.pt")
            self.assertEqual(set(load_payload(weights)), {"network", "spec", "policy"})
            write_bundle(weights, run / "submission")
            save_atomic({"obs": repr(make_env().reset()[1])}, run / "obs.pt")
            # A fresh interpreter that can see neither the engine nor this package.
            script = (
                "import importlib.util, sys\n"
                "spec = importlib.util.spec_from_file_location('entry', sys.argv[1])\n"
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
                "import torch\n"
                "obs = eval(torch.load(sys.argv[2])['obs'])\n"
                "agent = m.load_agent(unused=1); agent.reset(); move, fire = agent.act(obs)\n"
                "assert type(move) is int and 0 <= move <= 8 and type(fire) is bool\n"
                "assert 'game_engine' not in sys.modules and 'agent2' not in sys.modules\n"
                "print(agent.name)\n")
            done = subprocess.run(
                [sys.executable, "-I", "-c", script, str(run / "submission" / "inference.py"),
                 str(run / "obs.pt")], cwd=folder, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from algorithms import StandardLinUCB, SlidingWindowLinUCB, DiscountedLinUCB, EpsilonGreedy
from metrics import adaptation_time, aggregate, rolling_mean, summarize
from run_experiments import run_trial
from simulation import Settings, Simulation, SCENARIOS


class BanditTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(horizon=18, dimension=4, catalog_size=36,
                                 candidates_per_round=6, n_listeners=7, n_clusters=2,
                                 shift_round=6, trend_onset=6, trend_rise=2,
                                 trend_plateau=4, trend_decay=2)
        self.rng = np.random.default_rng(42)
        self.X = self.rng.normal(size=(12, 4))
        self.y = self.rng.integers(2, size=12)

    def test_streaming_estimates_match_batch_regression(self):
        policies = [StandardLinUCB(4, lambda_reg=0.7, alpha=0.4),
                    SlidingWindowLinUCB(4, window_size=3, lambda_reg=0.7, alpha=0.4),
                    DiscountedLinUCB(4, gamma=0.8, lambda_reg=0.7, alpha=0.4)]
        candidates = self.rng.normal(size=(5, 4))
        for n, (x, reward) in enumerate(zip(self.X, self.y), 1):
            for policy in policies:
                policy.update(x, reward)
                weights = np.ones(n)
                if isinstance(policy, SlidingWindowLinUCB):
                    weights[:max(0, n - 3)] = 0
                if isinstance(policy, DiscountedLinUCB):
                    weights = 0.8 ** np.arange(n - 1, -1, -1)
                batch_X, batch_y = self.X[:n], self.y[:n]
                A = 0.7 * np.eye(4) + batch_X.T @ (weights[:, None] * batch_X)
                b = batch_X.T @ (weights * batch_y)
                np.testing.assert_allclose(policy.A, A, atol=1e-12)
                np.testing.assert_allclose(policy.b, b, atol=1e-12)
                np.testing.assert_allclose(policy.theta, np.linalg.solve(A, b), atol=1e-12)
                if isinstance(policy, DiscountedLinUCB):
                    C = 0.7 * np.eye(4) + batch_X.T @ (weights[:, None] ** 2 * batch_X)
                    projected = np.linalg.solve(A, candidates.T).T
                    variance = np.einsum("ij,jk,ik->i", projected, C, projected)
                    expected = candidates @ np.linalg.solve(A, b) + 0.4 * np.sqrt(variance)
                    np.testing.assert_allclose(policy.C, C, atol=1e-12)
                    np.testing.assert_allclose(policy.scores(candidates), expected, atol=1e-12)

    def test_no_forgetting_limits_match_standard_linucb(self):
        policies = [StandardLinUCB(4, lambda_reg=1.3, alpha=0.7),
                    SlidingWindowLinUCB(4, window_size=50, lambda_reg=1.3, alpha=0.7),
                    DiscountedLinUCB(4, gamma=1, lambda_reg=1.3, alpha=0.7)]
        for x, reward in zip(self.X, self.y):
            for policy in policies:
                policy.update(x, reward)
        for policy in policies[1:]:
            np.testing.assert_allclose(policy.scores(self.X), policies[0].scores(self.X))
        self.assertGreater(np.trace(policies[0].A), 4 * 1.3)

    def test_epsilon_greedy_updates_only_selected_history(self):
        greedy = EpsilonGreedy(4, epsilon=0)
        greedy.update(np.eye(4)[2], 1)
        self.assertEqual(greedy.select(np.eye(4)), 2)
        random = EpsilonGreedy(4, epsilon=1, rng=np.random.default_rng(7))
        twin = EpsilonGreedy(4, epsilon=1, rng=np.random.default_rng(7))
        A, b = np.eye(4), np.zeros(4)
        for reward in self.y:
            choice = random.select(self.X)
            self.assertEqual(choice, twin.select(self.X))
            x = self.X[choice]
            random.update(x, reward)
            A += np.outer(x, x)
            b += reward * x
        np.testing.assert_allclose(random.A, A)
        np.testing.assert_allclose(random.b, b)

    def test_population_mean_bounds_and_linear_features(self):
        sim = Simulation(self.settings, "viral", 3)
        np.testing.assert_allclose(sim.offsets.mean(axis=0), 0, atol=1e-15)
        self.assertLessEqual(np.linalg.norm(sim.offsets, axis=1).max(), self.settings.offset_radius)
        self.assertLessEqual(np.linalg.norm(sim.z, axis=1).max(), 1 + 1e-12)
        self.assertLessEqual(np.linalg.norm(sim.features, axis=1).max(), 1 + 1e-12)
        for t in range(self.settings.horizon):
            tastes = sim.u[t] + sim.offsets
            individual = self.settings.mu0 + self.settings.kappa_prime * (sim.z @ tastes.T)
            self.assertGreaterEqual(individual.min(), 0.1 - 1e-12)
            self.assertLessEqual(individual.max(), 0.9 + 1e-12)
            np.testing.assert_allclose(individual.mean(axis=1), sim.features @ sim.theta[t])
            np.testing.assert_allclose(sim.expected_rewards(t), sim.contexts(t) @ sim.theta[t])
            track = sim.candidate_ids[t, 0]
            expected_reward = int(sim.reward_uniforms[t] < individual[track, sim.listener_ids[t]])
            self.assertEqual(sim.sample_reward(t, track), expected_reward)

    def test_preference_scenarios_and_event_boundaries(self):
        sims = {name: Simulation(self.settings, name, 4) for name in SCENARIOS}
        for sim in sims.values():
            np.testing.assert_allclose(np.linalg.norm(sim.u, axis=1), 1, atol=1e-12)
        stationary = sims["stationary"]
        np.testing.assert_allclose(stationary.u, np.tile(stationary.u[0], (18, 1)))
        self.assertEqual(stationary.variation_budget, 0)
        abrupt = sims["abrupt"]
        np.testing.assert_allclose(abrupt.u[:5], np.tile(abrupt.u[0], (5, 1)))
        np.testing.assert_allclose(abrupt.u[5:], np.tile(abrupt.u[5], (13, 1)))
        self.assertAlmostEqual(float(abrupt.u[0] @ abrupt.u[5]), 0, places=12)
        self.assertAlmostEqual(float(sims["gradual"].u[0] @ sims["gradual"].u[-1]), 0, places=12)
        viral = sims["viral"]
        self.assertEqual(viral.beta[5], 0)
        self.assertAlmostEqual(viral.beta[6], 0.3)
        self.assertAlmostEqual(viral.beta[7], 0.6)
        np.testing.assert_allclose(viral.beta[13:], 0)
        np.testing.assert_allclose(viral.u[13:], np.tile(viral.u[0], (5, 1)))

    def test_environment_streams_are_reproducible_and_shared(self):
        first = Simulation(self.settings, "stationary", 5)
        for name in SCENARIOS:
            other = Simulation(self.settings, name, 5)
            for field in ("features", "offsets", "candidate_ids", "listener_ids", "reward_uniforms"):
                np.testing.assert_array_equal(getattr(first, field), getattr(other, field))
            for candidates in other.candidate_ids:
                self.assertEqual(len(np.unique(candidates)), self.settings.candidates_per_round)

    def test_held_targets_use_post_event_windows_and_variable_oracle(self):
        np.testing.assert_allclose(rolling_mean([0, 1, 1], 2), [np.nan, 0.5, 1], equal_nan=True)
        self.assertEqual(adaptation_time(np.ones(8), np.ones(8), 3, 3, 0.9, 2), 2)
        self.assertEqual(adaptation_time([0.9, 0.9, 0.1, 0.9, 0.9, 0.9], np.ones(6),
                                         1, 1, 0.9, 3), 3)
        self.assertEqual(adaptation_time([0.1, 0.7], [0.2, 0.8], 1, 2, 0.8, 1), 1)
        self.assertIsNone(adaptation_time(np.full(8, 0.2), np.ones(8), 3, 2, 0.9, 2))

    def test_trial_logs_expected_regret_and_chosen_observations(self):
        sim = Simulation(self.settings, "stationary", 6)
        policy = StandardLinUCB(4, rng=np.random.default_rng(6))
        data = run_trial(sim, policy)
        chosen_features = sim.features[data["selected_track_ids"]]
        for t, track in enumerate(data["selected_track_ids"]):
            self.assertIn(track, sim.candidate_ids[t])
            self.assertEqual(data["rewards"][t], sim.sample_reward(t, track))
            self.assertAlmostEqual(data["expected_rewards"][t], sim.features[track] @ sim.theta[t])
            self.assertAlmostEqual(data["oracle_rewards"][t], sim.expected_rewards(t).max())
        expected_regret = np.sum(data["oracle_rewards"] - data["expected_rewards"])
        self.assertAlmostEqual(data["cumulative_regret"][-1], expected_regret)
        np.testing.assert_allclose(policy.A, np.eye(4) + chosen_features.T @ chosen_features)
        summary = summarize(data, "stationary", self.settings, 2, 0.9, 2, 3)
        self.assertAlmostEqual(summary["cumulative_dynamic_regret"], expected_regret)
        self.assertIsNone(summary["reaction_reached"])
        unrecovered = data | dict(expected_rewards=np.full(18, 0.2), rewards=np.ones(18))
        recovery = summarize(unrecovered, "viral", self.settings, 2, 0.9, 2, 3)
        self.assertFalse(recovery["recovery_reached"])
        self.assertIsNone(recovery["recovery_time"])

    def test_aggregation_keeps_censoring_separate_from_conditional_time(self):
        sim = Simulation(self.settings, "abrupt", 7)
        data = run_trial(sim, EpsilonGreedy(4, epsilon=0.1, rng=np.random.default_rng(7)))
        base = summarize(data, "abrupt", self.settings, 2, 0.9, 2, 3)
        base.update(scenario="abrupt", dimension=4, algorithm="linucb")
        rows = [base | dict(reaction_time=12, reaction_reached=True),
                base | dict(reaction_time=None, reaction_reached=False),
                base | dict(reaction_time=None, reaction_reached=False)]
        summary = aggregate(rows)[0]
        self.assertEqual(summary["n_runs"], 3)
        self.assertAlmostEqual(summary["reaction_reached_fraction"], 1 / 3)
        self.assertEqual(summary["reaction_time_if_reached"], 12)
        self.assertIsNone(summary["recovery_reached_fraction"])


if __name__ == "__main__":
    unittest.main()

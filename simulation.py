# This file simulates song recommendations for a population of listeners whose tastes can change over time.

import numpy as np

SCENARIOS = ("stationary", "gradual", "abrupt", "viral")


class Settings:
    # parameters taken/match those in report.
    def __init__(self, dimension=16):
        self.horizon = 10_000
        self.dimension = dimension
        self.catalog_size = 2_000
        self.candidates_per_round = 100
        self.n_listeners = 100
        self.n_clusters = 8
        self.cluster_std = 0.15
        self.mu0 = 0.5
        self.kappa = 0.4
        self.offset_radius = 0.3
        self.total_drift_degrees = 90.0
        self.abrupt_shift_degrees = 90.0
        self.shift_round = 5_000
        self.trend_onset = 5_000
        self.trend_peak = 0.6
        self.trend_rise = 100
        self.trend_plateau = 600
        self.trend_decay = 300

    @property
    def kappa_prime(self):
        return self.kappa / (1 + self.offset_radius)

    @property
    def trend_end_round(self):
        return self.trend_onset + self.trend_rise + self.trend_plateau + self.trend_decay


def unit(vector):
    return vector / np.linalg.norm(vector)


class Simulation:
    def __init__(self, settings, scenario, seed):
        self.settings = settings
        self.scenario = scenario
        self.seed = seed
        cfg = settings
        dims = cfg.dimension - 1
        streams = np.random.SeedSequence(seed).spawn(6)
        catalog_rng, offset_rng, taste_rng, candidate_rng, listener_rng, reward_rng = (
            np.random.default_rng(stream) for stream in streams
        )

        centers = np.array([unit(catalog_rng.normal(size=dims)) for _ in range(cfg.n_clusters + 1)])
        self.trend_cluster_id = cfg.n_clusters
        self.cluster_ids = np.arange(cfg.catalog_size, dtype=np.int32) % (cfg.n_clusters + 1)
        catalog_rng.shuffle(self.cluster_ids)
        raw = centers[self.cluster_ids] + catalog_rng.normal(
            scale=cfg.cluster_std, size=(cfg.catalog_size, dims)
        )
        self.z = raw / np.maximum(1.0, np.linalg.norm(raw, axis=1, keepdims=True))
        self.features = np.column_stack((np.ones(cfg.catalog_size), self.z)) / np.sqrt(2)

        self.offsets = np.zeros((cfg.n_listeners, dims))
        pairs = cfg.n_listeners // 2
        if pairs:
            directions = np.array([unit(offset_rng.normal(size=dims)) for _ in range(pairs)])
            radii = cfg.offset_radius * offset_rng.random(pairs) ** (1 / dims)
            offsets = directions * radii[:, None]
            self.offsets[: 2 * pairs : 2] = offsets
            self.offsets[1 : 2 * pairs : 2] = -offsets
            offset_rng.shuffle(self.offsets, axis=0)

        initial = unit(taste_rng.normal(size=dims))
        other = taste_rng.normal(size=dims)
        other = unit(other - (other @ initial) * initial)
        self.u = np.repeat(initial[None, :], cfg.horizon, axis=0)
        self.beta = np.zeros(cfg.horizon)
        if scenario == "gradual":
            angles = np.linspace(0, np.deg2rad(cfg.total_drift_degrees), cfg.horizon)
            self.u = np.cos(angles[:, None]) * initial + np.sin(angles[:, None]) * other
        elif scenario == "abrupt":
            angle = np.deg2rad(cfg.abrupt_shift_degrees)
            shifted = np.cos(angle) * initial + np.sin(angle) * other
            self.u[cfg.shift_round - 1 :] = shifted
        elif scenario == "viral":
            age = np.arange(1, cfg.horizon + 1) - cfg.trend_onset
            duration = cfg.trend_rise + cfg.trend_plateau + cfg.trend_decay
            rising = np.clip(age / cfg.trend_rise, 0, 1)
            falling = np.clip((duration - age) / cfg.trend_decay, 0, 1)
            self.beta = cfg.trend_peak * np.minimum(rising, falling)
            active = self.beta > 0
            weight = self.beta[active, None]
            trend = centers[self.trend_cluster_id]
            blend = (1 - weight) * initial + weight * trend
            self.u[active] = blend / np.linalg.norm(blend, axis=1, keepdims=True)

        self.theta = np.column_stack(
            (np.full(cfg.horizon, cfg.mu0), cfg.kappa_prime * self.u)
        ) * np.sqrt(2)
        self.candidate_ids = np.empty((cfg.horizon, cfg.candidates_per_round), dtype=np.int32)
        for t in range(cfg.horizon):
            self.candidate_ids[t] = candidate_rng.choice(
                cfg.catalog_size, size=cfg.candidates_per_round, replace=False
            )
        self.listener_ids = listener_rng.integers(cfg.n_listeners, size=cfg.horizon, dtype=np.int32)
        self.reward_uniforms = reward_rng.random(cfg.horizon)

    def contexts(self, t):
        return self.features[self.candidate_ids[t]]

    def expected_rewards(self, t):
        cfg = self.settings
        return cfg.mu0 + cfg.kappa_prime * (self.z[self.candidate_ids[t]] @ self.u[t])

    def sample_reward(self, t, track_id):
        cfg = self.settings
        taste = self.u[t] + self.offsets[self.listener_ids[t]]
        probability = cfg.mu0 + cfg.kappa_prime * (self.z[track_id] @ taste)
        return int(self.reward_uniforms[t] < probability)

    def variation_budget(self):
        return float(np.linalg.norm(np.diff(self.theta, axis=0), axis=1).sum())

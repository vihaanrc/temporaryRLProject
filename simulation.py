from dataclasses import dataclass

import numpy as np


SCENARIOS = ("stationary", "gradual", "abrupt", "viral")


@dataclass
class Settings:
    horizon: int = 10_000
    dimension: int = 16
    catalog_size: int = 2_000
    candidates_per_round: int = 100
    n_listeners: int = 100
    n_clusters: int = 8
    cluster_std: float = 0.15
    mu0: float = 0.5
    kappa: float = 0.4
    offset_radius: float = 0.3
    total_drift_degrees: float = 90.0
    abrupt_shift_degrees: float = 90.0
    shift_round: int = 5_000
    trend_onset: int = 5_000
    trend_peak: float = 0.6
    trend_rise: int = 100
    trend_plateau: int = 600
    trend_decay: int = 300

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
        s = settings
        d = s.dimension - 1
        streams = np.random.SeedSequence(seed).spawn(6)
        catalog_rng, offset_rng, taste_rng, candidate_rng, listener_rng, reward_rng = (
            np.random.default_rng(stream) for stream in streams
        )

        centers = np.array([unit(catalog_rng.normal(size=d)) for _ in range(s.n_clusters + 1)])
        self.trend_cluster_id = s.n_clusters
        self.cluster_ids = np.arange(s.catalog_size, dtype=np.int32) % (s.n_clusters + 1)
        catalog_rng.shuffle(self.cluster_ids)
        raw = centers[self.cluster_ids] + catalog_rng.normal(
            scale=s.cluster_std, size=(s.catalog_size, d)
        )
        self.z = raw / np.maximum(1.0, np.linalg.norm(raw, axis=1, keepdims=True))
        self.features = np.column_stack((np.ones(s.catalog_size), self.z)) / np.sqrt(2)

        # Opposite pairs make the realized population mean zero; an odd extra stays zero.
        self.offsets = np.zeros((s.n_listeners, d))
        pairs = s.n_listeners // 2
        if pairs:
            directions = np.array([unit(offset_rng.normal(size=d)) for _ in range(pairs)])
            radii = s.offset_radius * offset_rng.random(pairs) ** (1 / d)
            offsets = directions * radii[:, None]
            self.offsets[: 2 * pairs : 2] = offsets
            self.offsets[1 : 2 * pairs : 2] = -offsets
            offset_rng.shuffle(self.offsets, axis=0)

        initial = unit(taste_rng.normal(size=d))
        orthogonal = taste_rng.normal(size=d)
        orthogonal = unit(orthogonal - (orthogonal @ initial) * initial)
        self.u = np.repeat(initial[None, :], s.horizon, axis=0)
        self.beta = np.zeros(s.horizon)
        if scenario == "gradual":
            angles = np.linspace(0, np.deg2rad(s.total_drift_degrees), s.horizon)
            self.u = np.cos(angles[:, None]) * initial + np.sin(angles[:, None]) * orthogonal
        elif scenario == "abrupt":
            angle = np.deg2rad(s.abrupt_shift_degrees)
            shifted = np.cos(angle) * initial + np.sin(angle) * orthogonal
            self.u[s.shift_round - 1 :] = shifted
        elif scenario == "viral":
            # Reported event rounds are one-based; array indices are zero-based.
            age = np.arange(1, s.horizon + 1) - s.trend_onset
            duration = s.trend_rise + s.trend_plateau + s.trend_decay
            rising = np.clip(age / s.trend_rise, 0, 1)
            falling = np.clip((duration - age) / s.trend_decay, 0, 1)
            self.beta = s.trend_peak * np.minimum(rising, falling)
            active = self.beta > 0
            b = self.beta[active, None]
            blend = (1 - b) * initial + b * centers[-1]
            self.u[active] = blend / np.linalg.norm(blend, axis=1, keepdims=True)

        self.theta = np.column_stack(
            (np.full(s.horizon, s.mu0), s.kappa_prime * self.u)
        ) * np.sqrt(2)
        self.candidate_ids = np.empty((s.horizon, s.candidates_per_round), dtype=np.int32)
        for t in range(s.horizon):
            self.candidate_ids[t] = candidate_rng.choice(
                s.catalog_size, size=s.candidates_per_round, replace=False
            )
        self.listener_ids = listener_rng.integers(s.n_listeners, size=s.horizon, dtype=np.int32)
        self.reward_uniforms = reward_rng.random(s.horizon)

    def contexts(self, t):
        return self.features[self.candidate_ids[t]]

    def expected_rewards(self, t):
        s = self.settings
        return s.mu0 + s.kappa_prime * (self.z[self.candidate_ids[t]] @ self.u[t])

    def sample_reward(self, t, track_id):
        s = self.settings
        taste = self.u[t] + self.offsets[self.listener_ids[t]]
        probability = s.mu0 + s.kappa_prime * (self.z[track_id] @ taste)
        return int(self.reward_uniforms[t] < probability)

    @property
    def variation_budget(self):
        return float(np.linalg.norm(np.diff(self.theta, axis=0), axis=1).sum())

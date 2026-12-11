# Runs the full experiment and saves results

import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from algorithms import StandardLinUCB, SlidingWindowLinUCB, DiscountedLinUCB, EpsilonGreedy
from metrics import summarize, aggregate, rolling_mean
from plot_results import ENGAGEMENT_PANELS, POLICIES, plot_engagement, plot_results
from simulation import Settings, Simulation, SCENARIOS


LAMBDA = 1.0
ALPHA = 1.0
EPSILON = 0.1
WINDOWS = [200, 500, 1000]
GAMMAS = [0.99, 0.995, 0.999]
DIMENSIONS = [16, 32]
SEEDS = range(30)
OUTPUT_DIR = Path("results")
ROLLING_WINDOW = 100
TARGET_FRACTION = 0.9
HOLD_ROUNDS = 100
TREND_WINDOW = 1000


def make_algorithms(dimension, seed, windows, gammas):
    streams = np.random.SeedSequence([seed, dimension]).spawn(2 + len(windows) + len(gammas))
    rngs = [np.random.default_rng(stream) for stream in streams]
    model = StandardLinUCB(dimension, rngs[0], lambda_reg=LAMBDA, alpha=ALPHA)
    algorithms = [("linucb", model)]
    index = 1
    for window in windows:
        model = SlidingWindowLinUCB(dimension, window, rngs[index], lambda_reg=LAMBDA, alpha=ALPHA)
        algorithms.append((f"sw_linucb_w{window}", model))
        index += 1
    for gamma in gammas:
        model = DiscountedLinUCB(dimension, gamma, rngs[index], lambda_reg=LAMBDA, alpha=ALPHA)
        algorithms.append((f"d_linucb_gamma{gamma}", model))
        index += 1
    model = EpsilonGreedy(dimension, rngs[index], epsilon=EPSILON, lambda_reg=LAMBDA)
    algorithms.append(("epsilon_greedy", model))
    return algorithms


def run_trial(simulation, algorithm):
    horizon = simulation.settings.horizon
    data = {
        "rewards": np.empty(horizon, dtype=np.uint8),
        "expected_rewards": np.empty(horizon),
        "oracle_rewards": np.empty(horizon),
        "trend_flags": np.empty(horizon, dtype=bool),
        "selection_seconds": np.empty(horizon),
        "update_seconds": np.empty(horizon),
    }
    for t in range(horizon):
        contexts = simulation.contexts(t)
        expected = simulation.expected_rewards(t)
        started = perf_counter()
        choice = algorithm.select(contexts)
        data["selection_seconds"][t] = perf_counter() - started
        track = simulation.candidate_ids[t, choice]
        reward = simulation.sample_reward(t, track)
        started = perf_counter()
        algorithm.update(contexts[choice], reward)
        data["update_seconds"][t] = perf_counter() - started
        data["rewards"][t] = reward
        data["expected_rewards"][t] = expected[choice]
        data["oracle_rewards"][t] = expected.max()
        data["trend_flags"][t] = simulation.cluster_ids[track] == simulation.trend_cluster_id
    data["cumulative_regret"] = np.cumsum(data["oracle_rewards"] - data["expected_rewards"])
    return data


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True) # create results folder if not there

    curves = {}
    for panel in (*SCENARIOS, "gap", "share"):
        curves[panel] = {}
        for name in POLICIES:
            curves[panel][name] = []
    engagement = {scenario: {name: [] for name in POLICIES} for scenario in ENGAGEMENT_PANELS}

    rows = []
    writer = None
    with (OUTPUT_DIR / "runs.csv").open("w", newline="") as stream:
        for dimension in DIMENSIONS:
            settings = Settings(dimension=dimension)
            for seed in SEEDS:
                for scenario in SCENARIOS:
                    simulation = Simulation(settings, scenario, seed)
                    for name, algorithm in make_algorithms(dimension, seed, WINDOWS, GAMMAS):
                        data = run_trial(simulation, algorithm)
                        row = {"scenario": scenario, "dimension": dimension, "seed": seed, "algorithm": name,
                               "variation_budget": simulation.variation_budget()}
                        row.update(summarize(data, scenario, settings, ROLLING_WINDOW,
                                             TARGET_FRACTION, HOLD_ROUNDS, TREND_WINDOW))
                        rows.append(row)
                        if dimension == 16 and name in POLICIES:
                            curves[scenario][name].append(data["cumulative_regret"])
                            if scenario in engagement:
                                rolling_engagement = rolling_mean(data["expected_rewards"], ROLLING_WINDOW)
                                engagement[scenario][name].append(rolling_engagement)
                            if scenario == "abrupt":
                                gap = data["oracle_rewards"] - data["expected_rewards"]
                                curves["gap"][name].append(rolling_mean(gap, ROLLING_WINDOW))
                            elif scenario == "viral":
                                curves["share"][name].append(rolling_mean(data["trend_flags"], ROLLING_WINDOW))
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        stream.flush()
                        print(f"{scenario}, d={dimension}, seed={seed}, {name}: regret={row['cumulative_dynamic_regret']:.2f}")

    summary = aggregate(rows)
    with (OUTPUT_DIR / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    plot_settings = Settings(dimension=16)
    plot_results(curves, plot_settings, OUTPUT_DIR / "figure_1.png")
    plot_engagement(engagement, plot_settings, OUTPUT_DIR)


if __name__ == "__main__":
    main()

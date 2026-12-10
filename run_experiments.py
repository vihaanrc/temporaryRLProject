import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from algorithms import StandardLinUCB, SlidingWindowLinUCB, DiscountedLinUCB, EpsilonGreedy
from metrics import summarize, aggregate
from simulation import Settings, Simulation, SCENARIOS


LAMBDA = 1.0
ALPHA = 1.0
EPSILON = 0.1
WINDOWS = [200, 500, 1000]
GAMMAS = [0.99, 0.995, 0.999]
ROLLING_WINDOW = 100
TARGET_FRACTION = 0.9
HOLD_ROUNDS = 100
TREND_WINDOW = 1000


def make_algorithms(dimension, seed, windows, gammas):
    streams = np.random.SeedSequence([seed, dimension]).spawn(2 + len(windows) + len(gammas))
    rngs = iter(np.random.default_rng(stream) for stream in streams)
    algorithms = [("linucb", StandardLinUCB(dimension, lambda_reg=LAMBDA, alpha=ALPHA, rng=next(rngs)))]
    for window in windows:
        algorithms.append((f"sw_linucb_w{window}", SlidingWindowLinUCB(
            dimension, window_size=window, lambda_reg=LAMBDA, alpha=ALPHA, rng=next(rngs))))
    for gamma in gammas:
        algorithms.append((f"d_linucb_gamma{gamma}", DiscountedLinUCB(
            dimension, gamma=gamma, lambda_reg=LAMBDA, alpha=ALPHA, rng=next(rngs))))
    algorithms.append(("epsilon_greedy", EpsilonGreedy(
        dimension, epsilon=EPSILON, lambda_reg=LAMBDA, rng=next(rngs))))
    return algorithms


def run_trial(simulation, algorithm):
    horizon = simulation.settings.horizon
    data = {
        "rounds": np.arange(1, horizon + 1),
        "rewards": np.empty(horizon, dtype=np.uint8),
        "expected_rewards": np.empty(horizon),
        "oracle_rewards": np.empty(horizon),
        "selected_track_ids": np.empty(horizon, dtype=int),
        "trend_flags": np.empty(horizon, dtype=bool),
        "trend_weight": simulation.beta,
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
        data["selected_track_ids"][t] = track
        data["trend_flags"][t] = simulation.cluster_ids[track] == simulation.trend_cluster_id
    data["cumulative_regret"] = np.cumsum(data["oracle_rewards"] - data["expected_rewards"])
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--dimensions", type=int, nargs="+", choices=[16, 32])
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    args = parser.parse_args()

    seeds = args.seeds if args.seeds is not None else ([0] if args.quick else range(30))
    dimensions = args.dimensions if args.dimensions is not None else ([16] if args.quick else [16, 32])
    windows = [200] if args.quick else WINDOWS
    gammas = [0.995] if args.quick else GAMMAS
    window = 30 if args.quick else ROLLING_WINDOW
    hold = 20 if args.quick else HOLD_ROUNDS
    trend_window = 200 if args.quick else TREND_WINDOW
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "trajectories").mkdir()

    rows = []
    writer = None
    with (args.output / "runs.csv").open("w", newline="") as stream:
        for dimension in dimensions:
            if args.quick:
                settings = Settings(dimension=dimension, horizon=1200, shift_round=400,
                                    trend_onset=400, trend_rise=20, trend_plateau=100, trend_decay=40)
            else:
                settings = Settings(dimension=dimension)
            for seed in seeds:
                for scenario in args.scenarios:
                    simulation = Simulation(settings, scenario, seed)
                    for name, algorithm in make_algorithms(dimension, seed, windows, gammas):
                        data = run_trial(simulation, algorithm)
                        row = {"scenario": scenario, "dimension": dimension, "seed": seed, "algorithm": name,
                               "variation_budget": simulation.variation_budget}
                        row.update(summarize(data, scenario, settings, window, TARGET_FRACTION, hold, trend_window))
                        rows.append(row)
                        filename = f"{scenario}_d{dimension}_seed{seed}_{name}.npz"
                        np.savez_compressed(args.output / "trajectories" / filename, **data)
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        stream.flush()
                        print(f"{scenario}, d={dimension}, seed={seed}, {name}: regret={row['cumulative_dynamic_regret']:.2f}")

    summary = aggregate(rows)
    with (args.output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()

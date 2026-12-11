"""Combine full experiment batches and generate the final report figure."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import aggregate, rolling_mean
from run_experiments import GAMMAS, WINDOWS
from simulation import SCENARIOS, Settings

PLOT_POLICIES = {
    "linucb": "Standard",
    "sw_linucb_w1000": "Window 1,000",
    "d_linucb_gamma0.999": "Discount 0.999",
    "epsilon_greedy": "ε-greedy",
}
SCENARIO_TITLES = {
    "stationary": "Stationary",
    "gradual": "Gradual drift",
    "abrupt": "Abrupt shift",
    "viral": "Viral pulse",
}


def read_runs(batches):
    rows, trajectories = [], {}
    for batch in batches:
        with (batch / "runs.csv").open(newline="") as source:
            for row in csv.DictReader(source):
                scenario, algorithm = row["scenario"], row["algorithm"]
                dimension, seed = int(row["dimension"]), int(row["seed"])
                key = (dimension, seed, scenario, algorithm)
                if key in trajectories:
                    raise ValueError(f"Duplicate trial {key}")
                trajectories[key] = batch / "trajectories" / f"{scenario}_d{dimension}_seed{seed}_{algorithm}.npz"
                for field, value in row.items():
                    if field in ("scenario", "algorithm"):
                        continue
                    if field in ("dimension", "seed"):
                        row[field] = int(value)
                    elif field.endswith("_reached"):
                        row[field] = None if value == "" else value == "True"
                    else:
                        row[field] = float(value) if value else None
                rows.append(row)
    algorithms = [
        "linucb", *(f"sw_linucb_w{w}" for w in WINDOWS),
        *(f"d_linucb_gamma{g}" for g in GAMMAS), "epsilon_greedy",
    ]
    expected = set(product((16, 32), range(30), SCENARIOS, algorithms))
    if trajectories.keys() != expected:
        raise ValueError(f"Expected the full grid. Missing {len(expected - trajectories.keys())} trials, "
                         f"extra {len(trajectories.keys() - expected)} trials.")
    return sorted(rows, key=lambda r: (r["dimension"], r["seed"], r["scenario"], r["algorithm"])), trajectories


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()})


def plot_results(trajectories, destination):
    series = defaultdict(list)
    for scenario, policy, seed in product(SCENARIOS, PLOT_POLICIES, range(30)):
        with np.load(trajectories[(16, seed, scenario, policy)]) as trial:
            series[scenario, policy].append(trial["cumulative_regret"])
            if scenario == "abrupt":
                gap = trial["oracle_rewards"] - trial["expected_rewards"]
                series["gap", policy].append(rolling_mean(gap, 100))
            elif scenario == "viral":
                series["share", policy].append(rolling_mean(trial["trend_flags"], 100))

    settings = Settings(dimension=16)
    fig, axes = plt.subplots(3, 2, figsize=(8.5, 6.8))
    titles = {**SCENARIO_TITLES, "gap": "Abrupt shift · oracle gap", "share": "Viral pulse · trend-track share"}
    rounds = np.arange(1, settings.horizon + 1)
    for panel, axis in zip(titles, axes.flat):
        event_panel = panel in ("gap", "share")
        axis.set_title(titles[panel])
        if panel in ("abrupt", "viral", "gap", "share"):
            axis.axvline(settings.shift_round, linestyle=":", color="0.4")
        if panel in ("viral", "share"):
            axis.axvspan(settings.trend_onset, settings.trend_end_round, color="0.8", alpha=0.3)
        shown = (rounds >= 4250) & (rounds <= 7500) if event_panel else rounds >= 1
        for policy, label in PLOT_POLICIES.items():
            data = np.asarray(series[panel, policy])[:, shown]
            mean = data.mean(axis=0)
            se = data.std(axis=0, ddof=1) / np.sqrt(len(data))
            line, = axis.plot(rounds[shown], mean, label=label)
            axis.fill_between(rounds[shown], mean - se, mean + se, color=line.get_color(), alpha=0.12)
        axis.set_ylabel({"gap": "Expected reward gap", "share": "Track share"}.get(panel, "Cumulative regret"))
        axis.grid(axis="y", alpha=0.2)
        if event_panel:
            axis.set_xlabel("Round")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("batches", type=Path, nargs="+", help="Directories containing runs.csv and trajectories")
    args = parser.parse_args()
    rows, trajectories = read_runs(args.batches)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "runs.csv", rows)
    write_csv(args.output / "summary.csv", aggregate(rows))
    plot_results(trajectories, args.output / "figure_1.png")


if __name__ == "__main__":
    main()

"""Combine full experiment batches and generate the final report figure."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np

from metrics import aggregate, rolling_mean
from run_experiments import GAMMAS, WINDOWS
from simulation import SCENARIOS, Settings

PLOT_POLICIES = {
    "linucb": ("Standard", "#333333", "-"),
    "sw_linucb_w1000": ("Window 1,000", "#13658a", "--"),
    "d_linucb_gamma0.999": ("Discount 0.999", "#ab4929", "-."),
    "epsilon_greedy": ("ε-greedy", "#6e4d85", ":"),
}
PANELS = {
    "stationary": ("Stationary", "regret_stationary"),
    "gradual": ("Gradual drift", "regret_gradual"),
    "abrupt": ("Abrupt shift", "regret_abrupt"),
    "viral": ("Viral pulse", "regret_viral"),
    "gap": ("Abrupt shift: oracle gap", "abrupt_oracle_gap"),
    "share": ("Viral pulse: trend-track share", "viral_trend_share"),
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


def collect_plot_data(trajectories, rounds):
    series = defaultdict(list)
    for scenario, policy, seed in product(SCENARIOS, PLOT_POLICIES, range(30)):
        with np.load(trajectories[(16, seed, scenario, policy)]) as trial:
            if not np.array_equal(trial["rounds"], rounds):
                raise ValueError(f"Unexpected rounds for {scenario}, {policy}, seed {seed}")
            series[scenario, policy].append(trial["cumulative_regret"][24::25])
            if scenario == "abrupt":
                gap = trial["oracle_rewards"] - trial["expected_rewards"]
                series["gap", policy].append(rolling_mean(gap, 100)[4249:7500:10])
            elif scenario == "viral":
                series["share", policy].append(rolling_mean(trial["trend_flags"], 100)[4249:7500:10])

    statistics = {}
    for key, observations in series.items():
        data = np.stack(observations)
        statistics[key] = data.mean(axis=0), data.std(axis=0, ddof=1) / np.sqrt(len(data))
    return statistics


def draw_panel(axis, panel, series, settings, rounds, regret_upper):
    event_panel = panel not in SCENARIOS
    axis.set_title(PANELS[panel][0])
    if panel in ("abrupt", "viral", "gap", "share"):
        axis.axvline(settings.shift_round, linestyle=":", color="0.45", linewidth=0.8)
    if panel in ("viral", "share"):
        axis.axvspan(settings.trend_onset, settings.trend_end_round,
                     color="0.55", alpha=0.13, linewidth=0)
    x = rounds[4249:7500:10] if event_panel else rounds[24::25]
    for policy, (label, color, style) in PLOT_POLICIES.items():
        mean, se = series[panel, policy]
        axis.plot(x, mean, label=label, color=color, linestyle=style, linewidth=1.25)
        axis.fill_between(x, mean - se, mean + se, color=color, alpha=0.14, linewidth=0)

    if event_panel:
        axis.set(xlim=(4250, 7500), xlabel="Round", xticks=(4500, 5500, 6500, 7500))
        axis.set_ylim(bottom=0)
    else:
        axis.set(xlim=(0, settings.horizon), ylim=(0, regret_upper),
                 xticks=(0, 2500, 5000, 7500, 10_000))
    axis.set_ylabel({"gap": "Expected reward gap", "share": "Track share"}.get(panel, "Cumulative regret"))
    if panel == "share":
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.grid(axis="y", linewidth=0.5, alpha=0.24)


def plot_results(trajectories, destination):
    settings = Settings(dimension=16)
    rounds = np.arange(1, settings.horizon + 1)
    series = collect_plot_data(trajectories, rounds)
    regret_upper = max((mean + se).max() for (panel, _), (mean, se) in series.items()
                       if panel in SCENARIOS) * 1.03
    panel_dir = destination.parent / "figure_panels"
    panel_dir.mkdir(exist_ok=True)
    style = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 10.5, "axes.titlesize": 11, "axes.labelsize": 10.5,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(3, 2, figsize=(6.5, 5.55))
        for axis, (panel, (_, filename)) in zip(axes.flat, PANELS.items()):
            draw_panel(axis, panel, series, settings, rounds, regret_upper)
            individual, single_axis = plt.subplots(figsize=(3.23, 1.77))
            draw_panel(single_axis, panel, series, settings, rounds, regret_upper)
            individual.subplots_adjust(left=0.20, right=0.94, bottom=0.25, top=0.83)
            individual.savefig(panel_dir / f"{filename}.pdf")
            plt.close(individual)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
                   handlelength=2.1, columnspacing=1.15)
        fig.tight_layout(pad=0.85, rect=(0, 0.055, 1, 1))
        fig.savefig(destination, dpi=300)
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

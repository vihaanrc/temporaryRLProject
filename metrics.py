# Calculates relevant metrics

import numpy as np


def rolling_mean(values, window):
    result = np.full(len(values), np.nan)
    if len(values) >= window:
        totals = np.concatenate(([0], np.cumsum(values)))
        result[window - 1:] = (totals[window:] - totals[:-window]) / window
    return result


def adaptation_time(expected, oracle, event_round, window, fraction, hold):
    ratio = rolling_mean(expected, window) / rolling_mean(oracle, window)
    first = event_round - 1 + window - 1
    # Every rolling window must be entirely after the event.
    for start in range(first, len(expected) - hold + 1):
        if np.all(ratio[start:start + hold] >= fraction - 1e-12):
            return start - event_round + 1
    return None


def summarize(data, scenario, settings, window, fraction, hold, trend_window):
    expected = data["expected_rewards"]
    oracle = data["oracle_rewards"]
    result = {
        "cumulative_dynamic_regret": float(np.sum(oracle - expected)),
        "mean_observed_reward": float(np.mean(data["rewards"])),
        "mean_expected_reward": float(np.mean(expected)),
        "mean_oracle_reward": float(np.mean(oracle)),
        "mean_step_ms": float(np.mean(data["selection_seconds"] + data["update_seconds"]) * 1000),
        "reaction_time": None,
        "reaction_reached": None,
        "recovery_time": None,
        "recovery_reached": None,
        "trend_rate_before": None,
        "trend_rate_during": None,
        "trend_rate_after": None,
        "trend_rate_late_after": None,
    }
    if scenario == "abrupt":
        delay = adaptation_time(expected, oracle, settings.shift_round, window, fraction, hold)
        result["reaction_time"] = delay
        result["reaction_reached"] = delay is not None
    if scenario == "viral":
        delay = adaptation_time(expected, oracle, settings.trend_end_round, window, fraction, hold)
        result["recovery_time"] = delay
        result["recovery_reached"] = delay is not None
        onset = settings.trend_onset - 1
        end = settings.trend_end_round - 1
        trend = data["trend_flags"]
        periods = {
            "before": trend[max(0, onset - trend_window):onset],
            "during": trend[onset:end],
            "after": trend[end:end + trend_window],
            "late_after": trend[max(end, len(trend) - trend_window):],
        }
        for name, values in periods.items():
            result[f"trend_rate_{name}"] = float(np.mean(values)) if len(values) else None
    return result


def aggregate(rows):
    groups = {}
    for row in rows:
        key = (row["scenario"], row["dimension"], row["algorithm"])
        if key not in groups:
            groups[key] = []
        groups[key].append(row)
    summaries = []
    for (scenario, dimension, algorithm), group in sorted(groups.items()):
        summary = {
            "scenario": scenario, "dimension": dimension,
            "algorithm": algorithm, "n_runs": len(group),
        }
        for metric in ("cumulative_dynamic_regret", "mean_observed_reward",
                       "mean_expected_reward", "mean_step_ms"):
            values = []
            for row in group:
                values.append(row[metric])
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        for event in ("reaction", "recovery"):
            n_runs = 0
            times = []
            for row in group:
                reached = row[f"{event}_reached"]
                if reached is not None:
                    n_runs += 1
                    if reached:
                        times.append(row[f"{event}_time"])
            summary[f"{event}_reached_fraction"] = len(times) / n_runs if n_runs else None
            summary[f"{event}_time_if_reached"] = float(np.mean(times)) if times else None
        for period in ("before", "during", "after", "late_after"):
            values = []
            for row in group:
                value = row[f"trend_rate_{period}"]
                if value is not None:
                    values.append(value)
            summary[f"trend_rate_{period}"] = float(np.mean(values)) if values else None
        summaries.append(summary)
    return summaries

import numpy as np


def rolling_mean(values, window):
    result = np.full(len(values), np.nan)
    if len(values) >= window:
        totals = np.r_[0, np.cumsum(values)]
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
        groups.setdefault(key, []).append(row)
    summaries = []
    for (scenario, dimension, algorithm), group in sorted(groups.items()):
        summary = {
            "scenario": scenario, "dimension": dimension,
            "algorithm": algorithm, "n_runs": len(group),
        }
        for metric in ("cumulative_dynamic_regret", "mean_observed_reward",
                       "mean_expected_reward", "mean_step_ms"):
            values = [row[metric] for row in group]
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        for event in ("reaction", "recovery"):
            applicable = [row for row in group if row[f"{event}_reached"] is not None]
            times = [row[f"{event}_time"] for row in applicable if row[f"{event}_reached"]]
            summary[f"{event}_reached_fraction"] = len(times) / len(applicable) if applicable else None
            summary[f"{event}_time_if_reached"] = float(np.mean(times)) if times else None
        for period in ("before", "during", "after", "late_after"):
            values = [row[f"trend_rate_{period}"] for row in group if row[f"trend_rate_{period}"] is not None]
            summary[f"trend_rate_{period}"] = float(np.mean(values)) if values else None
        summaries.append(summary)
    return summaries

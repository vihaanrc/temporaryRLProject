
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


POLICIES = {
    "linucb": "Standard",
    "sw_linucb_w1000": "Window 1,000",
    "d_linucb_gamma0.999": "Discount 0.999",
    "epsilon_greedy": "ε-greedy",
}


def plot_results(curves, settings, destination):
    titles = {
        "stationary": "Stationary",
        "gradual": "Gradual drift",
        "abrupt": "Abrupt shift",
        "viral": "Temporary trend",
        "gap": "Reward gap after the shift",
        "share": "Trend recommendations",
    }
    fig, axes = plt.subplots(3, 2, figsize=(8.5, 6.8))
    rounds = np.arange(1, settings.horizon + 1)
    for panel, axis in zip(titles, axes.flat):
        axis.set_title(titles[panel])
        if panel in ("abrupt", "viral", "gap", "share"):
            axis.axvline(settings.shift_round, linestyle=":", color="0.4")
        if panel in ("viral", "share"):
            axis.axvspan(settings.trend_onset, settings.trend_end_round, color="0.8", alpha=0.3)

        if panel in ("gap", "share"):
            shown = (rounds >= 4250) & (rounds <= 7500)
        else:
            shown = rounds >= 1
        for name, label in POLICIES.items():
            data = np.asarray(curves[panel][name])[:, shown]
            mean = data.mean(axis=0)
            se = data.std(axis=0, ddof=1) / np.sqrt(len(data))
            line, = axis.plot(rounds[shown], mean, label=label)
            axis.fill_between(rounds[shown], mean - se, mean + se,
                              color=line.get_color(), alpha=0.12)

        if panel == "gap":
            axis.set_ylabel("Expected reward gap")
        elif panel == "share":
            axis.set_ylabel("Track share")
        else:
            axis.set_ylabel("Cumulative regret")
        axis.grid(axis="y", alpha=0.2)
        if panel in ("gap", "share"):
            axis.set_xlabel("Round")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(destination, dpi=180)
    plt.close(fig)

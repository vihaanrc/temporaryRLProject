
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np


POLICIES = {
    "linucb": "Standard",
    "sw_linucb_w1000": "Window 1,000",
    "d_linucb_gamma0.999": "Discount 0.999",
    "epsilon_greedy": "ε-greedy",
}
ENGAGEMENT_PANELS = {"abrupt": "Abrupt shift", "viral": "Viral pulse"}
ENGAGEMENT_STYLES = {
    "linucb": ("#333333", "-"),
    "sw_linucb_w1000": ("#13658a", "--"),
    "d_linucb_gamma0.999": ("#ab4929", "-."),
    "epsilon_greedy": ("#6e4d85", ":"),
}


def mean_and_standard_error(data):
    return data.mean(axis=0), data.std(axis=0, ddof=1) / np.sqrt(len(data))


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
            mean, se = mean_and_standard_error(data)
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


def plot_engagement(curves, settings, output_dir):
    """Export the two vector panels used in the report's engagement figure."""
    rounds = np.arange(1, settings.horizon + 1)
    shown = (rounds >= 4250) & (rounds <= 7500)
    with plt.rc_context({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
        "font.size": 11.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 11.5,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "pdf.fonttype": 42,
    }):
        for scenario, title in ENGAGEMENT_PANELS.items():
            fig, axis = plt.subplots(figsize=(3.23, 1.77))
            fig.subplots_adjust(left=0.225, right=0.905, top=0.795, bottom=0.31)
            axis.spines[["right", "top"]].set_visible(False)
            axis.set_axisbelow(True)
            axis.grid(axis="y", alpha=0.25, linewidth=0.65)
            event_round = settings.shift_round if scenario == "abrupt" else settings.trend_onset
            axis.axvline(event_round, color="0.46", linestyle=":", linewidth=0.9)
            if scenario == "viral":
                axis.axvspan(settings.trend_onset, settings.trend_end_round, color="0.92", zorder=0)

            for name, (color, linestyle) in ENGAGEMENT_STYLES.items():
                data = np.asarray(curves[scenario][name])[:, shown]
                mean, se = mean_and_standard_error(data)
                axis.fill_between(rounds[shown], mean - se, mean + se,
                                  color=color, alpha=0.13, linewidth=0)
                axis.plot(rounds[shown], mean, color=color, linestyle=linestyle, linewidth=1.1)

            axis.set_title(title, pad=7)
            axis.set_ylabel("Expected engagement", labelpad=3)
            axis.set(xlim=(4250, 7500), ylim=(0.4, 0.75), xlabel="Round",
                     xticks=[4500, 5500, 6500, 7500], yticks=[0.4, 0.5, 0.6, 0.7])
            axis.tick_params(length=3, pad=3)
            axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            fig.savefig(output_dir / f"engagement_{scenario}.pdf")
            plt.close(fig)

# Music recommendation with non-stationary bandits

Compares LinUCB, Sliding-Window LinUCB, Discounted LinUCB, and linear epsilon-greedy.
Listeners have fixed personal offsets and a shared taste that can stay fixed,
drift, change abruptly, or follow a temporary trend.

```bash
python3 -m pip install -r requirements.txt
python3 run_experiments.py --quick --output results/quick
```

Run all 30 seeds, both dimensions, and every parameter setting:

```bash
python3 run_experiments.py --output results/paper
```

Or run a subset:

```bash
python3 run_experiments.py --seeds 0 1 --dimensions 16 --scenarios abrupt viral --output results/subset
```

Use a new output directory for each run. The full experiment has 1,920 trials.
Simulation settings are in `simulation.py`; policy and metric settings are at
the top of `run_experiments.py`. The quick run uses shorter event timings.

Each output directory contains `runs.csv`, `summary.csv`, and per-round NumPy
files in `trajectories/`. Regret uses population expected rewards and the best
available candidate each round. The oracle reward is allowed to vary.

Reaction and recovery require the rolling expected reward to reach 90% of the
rolling oracle reward for a sustained interval. Recovery starts when the viral
pulse ends. Blank times mean the target was not reached or the metric does not
apply; the `*_reached` columns distinguish these cases. Summary times average
only successful runs and should be read alongside their reached fractions.

Run the numerical checks:

```bash
python3 -m unittest -v test_bandits.py
```

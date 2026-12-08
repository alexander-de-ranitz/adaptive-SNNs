"""Plot the behaviour of a pre-trained network on the pendulum task (learning off), as simulated by
scripts/snellius/run_pre_trained_network/run.py:
    1. the pendulum state and the control output over the whole run,
    2. a spike raster of all neurons over a 1 s window.
"""

import argparse
import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from adaptive_snn.models.environments import PendulumEnvironment
from adaptive_snn.utils.save_helper import load_named_result

RESULTS_DIR = "results/run_pre_trained_network_20261112_174840/results"
FIGURES_DIR = "figures/run_pre_trained_network"

ENV_WARMUP_TIME = 0.25  # The pendulum is held still for the first 0.25 s of each episode (env_warmup_fn)
STATE_COLOR = "#2a78d6"
CONTROL_COLOR = "#eb6834"
OPTIMAL_CONTROL_COLOR = "0.2"
# The first 10% of neurons code for left torque, the next 10% for right torque, the rest are hidden
POPULATION_COLORS = {"Left": "#2a78d6", "Right": "#eb6834", "Hidden": "#1baf7a"}


def plot_trajectory(run, save_path):
    t = run["ts"] - run["ts"][0]
    angle, velocity, episode_time = run["pendulum_state"].T

    fig, axes = plt.subplots(3, 1, figsize=(6.5, 4.0), sharex=True)
    panels = [
        (np.degrees(angle), r"Angle ($^\circ$)", STATE_COLOR),
        (np.degrees(velocity), r"Ang. velocity ($^\circ$/s)", STATE_COLOR),
        (run["control_signal"][:, 0], "Control output", CONTROL_COLOR),
    ]
    # Episode starts, from the reset of the episode time (the run starts mid-episode)
    reset_idx = np.flatnonzero(np.diff(episode_time) < 0) + 1
    episode_starts = t[reset_idx]
    for ax, (y, label, color) in zip(axes, panels):
        ax.axhline(0.0, color="lightgrey", lw=0.6, zorder=0)
        for start in episode_starts:
            ax.axvspan(start, start + ENV_WARMUP_TIME, color="0.9", lw=0, zorder=0)
        # Insert NaNs at the resets, so that the line is not connected across episodes
        ax.plot(
            np.insert(t, reset_idx, np.nan),
            np.insert(y, reset_idx, np.nan),
            color=color,
        )
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].axvspan(
        np.nan, np.nan, color="0.9", lw=0, label="Pendulum held (episode start)"
    )
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False)

    # Optimal (LQR) control for the linearised pendulum, as used for the reward: u = -K [angle, velocity]
    K = np.asarray(PendulumEnvironment().control_gain)
    optimal_control = -(run["pendulum_state"][:, :2] @ K.T)[:, 0]
    axes[2].lines[-1].set_label("Network")
    axes[2].plot(
        np.insert(t, reset_idx, np.nan),
        np.insert(optimal_control, reset_idx, np.nan),
        color=OPTIMAL_CONTROL_COLOR,
        lw=0.8,
        linestyle="--",
        label="Optimal (LQR)",
    )
    axes[2].legend(loc="lower left", frameon=False, ncol=2)
    axes[-1].set_xlabel("Time (s)")
    axes[-1].set_xlim(t[0], t[-1])
    fig.align_ylabels(axes)
    fig.savefig(save_path)
    plt.close(fig)


def plot_raster(run, start, duration, save_path):
    t = run["ts"] - run["ts"][0]
    window = (t >= start) & (t < start + duration)
    step, neuron = np.nonzero(run["spikes"][window])
    spike_times = t[window][step]

    N = run["spikes"].shape[1]
    bounds = {"Left": (0, N // 10), "Right": (N // 10, N // 5), "Hidden": (N // 5, N)}

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    for name, (lo, hi) in bounds.items():
        in_pop = (neuron >= lo) & (neuron < hi)
        ax.scatter(
            spike_times[in_pop],
            neuron[in_pop],
            s=2.5,
            marker=".",
            linewidths=0,
            color=POPULATION_COLORS[name],
            rasterized=True,
        )
    for lo, _ in list(bounds.values())[1:]:
        ax.axhline(lo - 0.5, color="0.5", lw=0.5)
    ax.set_yticks([(lo + hi) / 2 for lo, hi in bounds.values()], list(bounds))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(N - 0.5, -0.5)  # Neuron 0 at the top
    ax.set_xlim(start, start + duration)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Neuron population")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(save_path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--figures_dir", type=str, default=FIGURES_DIR)
    parser.add_argument(
        "--raster_start",
        type=float,
        default=2.5,
        help="Start (s, from the start of the run) of the raster window. "
        "The default lies just after the warm-up of the second episode.",
    )
    parser.add_argument("--raster_duration", type=float, default=1.0)
    args = parser.parse_args()

    (path,) = glob.glob(str(Path(args.results_dir) / "*.npz"))
    run = load_named_result(path)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    plot_trajectory(run, figures_dir / "pendulum_trajectory.pdf")
    plot_raster(
        run,
        args.raster_start,
        args.raster_duration,
        figures_dir / "spike_raster.pdf",
    )

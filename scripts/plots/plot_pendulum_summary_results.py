import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import ScaledTranslation

from adaptive_snn.utils.plot_cli import data_and_out_dirs, results_parser
from adaptive_snn.utils.results import find_runs

DELTA_V_ORDER = ["None", "-5", "-7", "-9", "-11", "-13", "-15", "inf"]
NOISE_FLOOR_ORDER = [2e-08, 5e-09]
NOISE_FLOOR_LABELS = {2e-08: r"$\sigma_\xi = 20 nS$", 5e-09: r"$\sigma_\xi = 5 nS$"}
NOISE_FLOOR_COLORS = {2e-08: "#2a78d6", 5e-09: "#eb6834"}
# Fixed color per delta_V so a value keeps its color across figures.
DELTA_V_COLORS = {
    "None": "#3d3d3a",
    "-13": "#2a78d6",
    "-11": "#eb6834",
    "-9": "#1baf7a",
    "-7": "#eda100",
    "-5": "#e87ba4",
    "inf": "#6250d6",
}


def make_delta_V_label(delta_v):
    if delta_v == "None":
        return "Default"
    elif delta_v == "inf":
        return "Spike-gated"
    else:
        return rf"$\Delta V=2^{{{delta_v}}}$"


def delta_V_key(params):
    """The delta_V of a run, as in DELTA_V_ORDER."""
    if params["network"] == "EligibilityLIFNetwork":
        return "None"
    exponent = params["delta_V_exponent"]
    return "inf" if math.isinf(exponent) else str(int(exponent))


def window_stats(run, window):
    """Average episode duration, reward, recurrent weight and hidden rate in
    non-overlapping windows of `window` seconds. The first row is the raw
    instantaneous state at t=0 (rather than the first window's average), so
    curves start at the true initial value instead of at t=window/2."""
    ts = run["ts"]
    stride = max(int(round(window / (ts[1] - ts[0]))), 1)
    idx = np.arange(0, len(ts), stride)
    n_ep = run["episode_count"].astype(np.float64).squeeze()
    len_sum = run["episode_length_sum"].astype(np.float64).squeeze()
    reward = run["mean_reward"].astype(np.float64).squeeze()
    W_recurrent = run["mean_W_actor_recurrent"].astype(np.float64).squeeze()
    rate_H = run["mean_filtered_spikes_H"].astype(np.float64).squeeze()
    balance = run["mean_balance"].astype(np.float64).squeeze()

    t = [float(ts[0])]
    episode_duration = [np.nan]
    mean_reward = [float(reward[0])]
    mean_W_actor_recurrent = [float(W_recurrent[0])]
    rate_H_list = [float(rate_H[0])]
    mean_balance = [float(balance[0])]
    for a, b in zip(idx[:-1], idx[1:]):
        d_ep = n_ep[b] - n_ep[a]
        t.append(0.5 * (ts[a] + ts[b]))
        episode_duration.append(
            (len_sum[b] - len_sum[a]) / d_ep if d_ep > 0 else np.nan
        )
        mean_reward.append(np.mean(reward[a:b]))
        mean_W_actor_recurrent.append(np.mean(W_recurrent[a:b]))
        rate_H_list.append(np.mean(rate_H[a:b]))
        mean_balance.append(np.nanmean(balance[a:b]))
    return {
        "t": np.array(t),
        "episode_duration": np.array(episode_duration),
        "mean_reward": np.array(mean_reward),
        "mean_W_actor_recurrent": np.array(mean_W_actor_recurrent),
        "rate_H": np.array(rate_H_list),
        "mean_balance": np.array(mean_balance),
    }


def load_all_stats(data_dir, window, centering=True):
    """Return stats[delta_v][noise_floor][lr] = list of per-seed window_stats dicts,
    containing only the delta_V / noise floor / lr combinations present in the data.
    Only the ungated rule and the gated rule (GatedLIFNetwork) are included; the gated
    rule only with per-neuron centering, or only without it if centering is False."""
    stats = {}
    for run in find_runs(data_dir):
        params = run.params
        delta_v, noise_floor = delta_V_key(params), params["noise_floor"]
        if delta_v not in DELTA_V_ORDER or noise_floor not in NOISE_FLOOR_ORDER:
            continue
        main_network = params["network"] == "EligibilityLIFNetwork" or (
            params["network"] == "GatedLIFNetwork" and params["centering"] == centering
        )
        if not main_network:
            continue
        print(f"Loading {run.files[0].name} ({len(run.files)} chunks)")
        stats.setdefault(delta_v, {}).setdefault(noise_floor, {}).setdefault(
            params["lr"], []
        ).append(window_stats(run.load(), window))
    if not stats:
        raise ValueError(
            f"No runs to plot in {data_dir} (centering={centering}); "
            "pass --uncentered for uncentered GatedLIFNetwork runs."
        )
    return stats


def present_params(stats):
    """Delta_V values, noise floors and lrs present in `stats`, in plotting order.
    lrs are per delta_V, so shading only distinguishes lrs within one delta_V."""
    delta_vs = [dv for dv in DELTA_V_ORDER if dv in stats]
    noise_floors = [
        nf for nf in NOISE_FLOOR_ORDER if any(nf in stats[dv] for dv in delta_vs)
    ]
    lrs = {
        dv: sorted({lr for nf in stats[dv] for lr in stats[dv][nf]}) for dv in delta_vs
    }
    return delta_vs, noise_floors, lrs


def average_stats(stats_list, key):
    """Average a stat across seeds on the shared time grid (all runs share dt/window)."""
    values = np.stack([s[key] for s in stats_list])
    return stats_list[0]["t"], np.nanmean(values, axis=0)


def style(ax, ylabel):
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def plot_summary(stats, out_dir, window, show, max_time=None):
    delta_vs, noise_floors, lrs = present_params(stats)
    panels = [
        ("episode_duration", "mean ep. duration (s)"),
        ("mean_reward", "mean reward"),
    ]
    fig, axs = plt.subplots(
        len(noise_floors),
        len(panels),
        figsize=(6, 2.0 * len(noise_floors)),
        sharex=True,
        squeeze=False,
    )

    for row, noise_floor in enumerate(noise_floors):
        for col, (key, ylabel) in enumerate(panels):
            ax = axs[row, col]
            for delta_v in delta_vs:
                for lr in lrs[delta_v]:
                    seed_stats = stats[delta_v].get(noise_floor, {}).get(lr)
                    if not seed_stats:
                        continue
                    t, values = average_stats(seed_stats, key)
                    if key == "mean_reward":
                        t, values = (
                            t[1:],
                            values[1:],
                        )  # Skip first value, which is close to 0 because the running mean starts at 0
                    ax.plot(
                        t,
                        values,
                        lw=1.4,
                        color=DELTA_V_COLORS[delta_v],
                        label=f"{make_delta_V_label(delta_v)}",
                    )
            style(ax, ylabel)
            ax.legend(fontsize=6, frameon=False, loc="best")
            if max_time is not None:
                ax.set_xlim(0, max_time)

    for ax in axs[-1]:
        ax.set_xlabel("time (s)")
        y0, y1 = ax.get_ylim()
        ax.vlines([300], y0, y1, color="k", linestyle="--", lw=0.5, alpha=0.5)
        ax.set_ylim(y0, y1)

    for i, ax in enumerate(axs.flat):
        offset = ScaledTranslation(-0.12, 0.12, fig.dpi_scale_trans)
        ax.text(
            0,
            1,
            rf"\textbf{{{chr(ord('A') + i)}}}",
            transform=ax.transAxes + offset,
            fontsize=10,
            va="top",
            ha="right",
        )

    fig.tight_layout()

    fig.savefig(out_dir / "pendulum_summary.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(
        out_dir / "pendulum_summary.png", dpi=300, bbox_inches="tight", pad_inches=0.01
    )
    if show:
        plt.show()
    plt.close(fig)


def plot_seed_detail(stats, out_dir, window, show):
    """Per-seed detail: one column per delta_V, one row per quantity, with
    all seeds shown individually (colored by noise floor, not averaged)."""
    rows = [
        ("episode_duration", "mean episode duration (s)"),
        ("mean_W_actor_recurrent", "mean W recurrent"),
        ("rate_H", "mean hidden pop. rate"),
        ("mean_balance", "mean balance"),
    ]
    delta_vs, noise_floors, lrs = present_params(stats)
    fig, axs = plt.subplots(
        len(rows),
        len(delta_vs),
        figsize=(max(3.2 * len(delta_vs), 5), 2.6 * len(rows)),
        sharex=True,
        sharey="row",
        squeeze=False,
    )

    for col, delta_v in enumerate(delta_vs):
        for row, (key, ylabel) in enumerate(rows):
            ax = axs[row, col]
            is_top_row = row == 0
            for noise_floor in noise_floors:
                for lr in lrs[delta_v]:
                    color = NOISE_FLOOR_COLORS[noise_floor]
                    seed_stats_list = stats[delta_v].get(noise_floor, {}).get(lr, [])
                    for seed_stats in seed_stats_list:
                        ax.plot(
                            seed_stats["t"],
                            seed_stats[key],
                            color=color,
                            lw=1.0,
                            alpha=0.3 if is_top_row else 0.85,
                        )
                    if is_top_row and seed_stats_list:
                        t, mean_values = average_stats(seed_stats_list, key)
                        ax.plot(t, mean_values, color=color, lw=1.8, alpha=1.0)
            style(ax, ylabel if col == 0 else "")
        axs[0, col].set_title(make_delta_V_label(delta_v), fontsize=10)

        legend_handles = [
            plt.Line2D(
                [],
                [],
                color=NOISE_FLOOR_COLORS[nf],
                lw=1.4,
                label=NOISE_FLOOR_LABELS[nf],
            )
            for nf in noise_floors
            if stats[delta_v].get(nf)
        ]
        for ax in axs[:, col]:
            ax.legend(handles=legend_handles, fontsize=8, frameon=False, loc="best")

    for ax in axs[-1]:
        ax.set_xlabel("time (s)")
    fig.suptitle(
        f"Per-seed episode duration, recurrent weight and hidden rate (window={window:g} s)"
    )
    fig.tight_layout()

    fig.savefig(out_dir / "delta_V_noise_seed_detail.pdf")
    fig.savefig(out_dir / "delta_V_noise_seed_detail.png", dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = results_parser()
    parser.add_argument(
        "--window", type=float, default=50.0, help="averaging window (s)"
    )
    parser.add_argument("--time", type=float, default=None, help="max time to plot (s)")
    parser.add_argument(
        "--uncentered",
        action="store_true",
        help="plot uncentered GatedLIFNetwork runs instead of centered ones",
    )
    args = parser.parse_args()
    for data_dir, out_dir in data_and_out_dirs(args):
        stats = load_all_stats(data_dir, args.window, centering=not args.uncentered)
        plot_summary(stats, out_dir, args.window, args.show, args.time)
        # plot_seed_detail(stats, out_dir, args.window, args.show)


if __name__ == "__main__":
    main()

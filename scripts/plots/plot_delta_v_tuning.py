import os
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import LogFormatterMathtext, LogLocator
from matplotlib.transforms import ScaledTranslation

from adaptive_snn.models.networks import GatedLIFNetwork
from adaptive_snn.utils.plot_cli import data_and_out_dirs, results_parser

# Style of the ungated rule (a constant gate) in panel B
NO_GATING_STYLE = dict(color="grey", linestyles="dashed")
BAR_WIDTH = 0.7


def build_dataframe(data_dir: Path) -> pd.DataFrame:
    """One row per (file, per-neuron centered trace). Each file holds the weight updates of many parallel trials per
    window, of shape (n_windows, n_trials, n_traces), split into the part driven by the trial's own counterfactual RPE
    (perturbed neuron minus unperturbed twin) and the part driven by the summed RPEs of all other trials (the external
    noise)."""
    rows = []
    for name in sorted(os.listdir(data_dir)):
        if not name.endswith(".npz"):
            continue
        data = np.load(data_dir / name)
        n_windows, n_trials, n_traces = data["task_updates"].shape
        dw_task = data["task_updates"].reshape(-1, n_traces)
        # Remove the contribution of the mean RPE of the other trials from the external noise
        dw_noise = data["noise_updates"].reshape(-1, n_traces) - (n_trials - 1) * data[
            "mean_rpe"
        ] * data["eligibility_sums"].reshape(-1, n_traces)

        # SNR = E[dw]^2 / Var[dw]. The external noise is independent and zero-mean, such that E[dw] = E[dw_task] and
        # Var[dw] = Var[dw_task] + Var[dw_noise]. The squared mean is corrected for its estimation bias (var / n).
        var_task = dw_task.var(0, ddof=1)
        snr = (dw_task.mean(0) ** 2 - var_task / dw_task.shape[0]) / (
            var_task + dw_noise.var(0, ddof=1)
        )

        for trace, label in enumerate(data["trace_labels"]):
            label = str(label)
            if not label.endswith("_centered"):
                continue  # Only per-neuron centering is shown (the SNR hardly depends on the centering variant)
            base = label.removesuffix("_centered")
            is_gated = base.startswith("gated_")
            rows.append(
                {
                    "filename": name,
                    "method": "gated" if is_gated else base,
                    "dv": float(base.removeprefix("gated_")) if is_gated else np.nan,
                    "N": n_trials,
                    "SNR": snr[trace],
                }
            )
    return pd.DataFrame(rows)


def compute_exponent(dv: float) -> int:
    return int(round(-np.log2(dv)))


def plot_figure(df: pd.DataFrame, save_path: Path, show: bool = False):
    # Mean and 95% CI over runs (seeds), each run being an independent network of parallel trials
    summary = df.groupby(["method", "dv"], as_index=False, dropna=False)["SNR"].agg(
        ["mean", "std", "count"]
    )
    summary["ci"] = 1.96 * summary["std"] / np.sqrt(summary["count"])
    for _, row in summary.iterrows():
        print(
            f"{row['method']:8s} dv={row['dv']:.3g} ({int(row['count'])} files): "
            f"SNR {row['mean']:.4f} ± {row['ci']:.4f}"
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 1.9))

    gated = summary[summary["method"] == "gated"].sort_values("dv")
    dvs = gated["dv"].to_numpy(dtype=float)
    dv_norm = LogNorm(vmin=dvs.min(), vmax=dvs.max())
    dv_cmap = LinearSegmentedColormap.from_list(
        "Greens_r_trimmed",
        plt.cm.Greens_r(np.linspace(0.0, 0.75, 256)),
    )
    dv_labels = [rf"$2^{{{-compute_exponent(dv)}}}$" for dv in dvs]

    # Panel A: SNR of every rule
    bars = (
        [(summary[summary["method"] == "spike"].iloc[0], "black")]
        + [(row, dv_cmap(dv_norm(row["dv"]))) for _, row in gated.iterrows()]
        + [(summary[summary["method"] == "ungated"].iloc[0], "grey")]
    )
    for x, (row, color) in enumerate(bars):
        ax1.bar(x, row["mean"], width=BAR_WIDTH, color=color)
        ax1.errorbar(
            x, row["mean"], yerr=row["ci"], color="black", linewidth=1, capsize=0
        )
    ax1.set_xticks(range(len(bars)), ["Spike"] + dv_labels + ["None"])

    # Panel B: shape of the gating functions
    network = GatedLIFNetwork(N_neurons=1, dt=1e-4, N_inputs=0)
    voltages = np.linspace(-75 * 1e-3, -50 * 1e-3, int(1e5))
    for dv, label in zip(dvs, dv_labels):
        gating_values = network.gating_function(voltages, delta_V=dv)
        gating_values = gating_values / gating_values.max()  # Normalize to [0, 1]
        ax2.plot(
            voltages * 1e3,
            gating_values,
            label=label,
            color=dv_cmap(dv_norm(dv)),
            linewidth=2.5,
        )
    ax2.hlines(1.0, xmin=-60, xmax=-50, **NO_GATING_STYLE)
    ax2.set_xlim(-60, -50)
    ax2.set_ylim(-0.05, 1.1)

    sm = plt.cm.ScalarMappable(norm=dv_norm, cmap=dv_cmap)
    sm.set_array([])
    colorbar = fig.colorbar(sm, ax=ax2, label=r"$\Delta V (V)$", aspect=15)
    colorbar.locator = LogLocator(base=2)
    colorbar.formatter = LogFormatterMathtext(base=2)
    colorbar.update_ticks()

    ax1.set_ylabel(r"SNR")
    ax1.set_xlabel("Gating function (V)")
    ax2.set_xlabel("Membrane voltage (mV)")
    ax2.set_ylabel(r"Gating $f_i(V_i)$")

    for ax, label in zip([ax1, ax2], [r"\textbf{A}", r"\textbf{B}"]):
        offset = ScaledTranslation(-0.12, 0.12, fig.dpi_scale_trans)
        ax.text(
            0,
            1,
            label,
            transform=ax.transAxes + offset,
            fontsize=10,
            va="top",
            ha="right",
        )

    fig.savefig(save_path, bbox_inches="tight", dpi=300, pad_inches=0.01)
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    args = results_parser().parse_args()
    for data_dir, out_dir in data_and_out_dirs(args):
        df = build_dataframe(data_dir)
        print(f"Loaded {df['filename'].nunique()} runs from {data_dir}")
        plot_figure(df=df, save_path=out_dir / "delta_v_tuning_snr.pdf", show=args.show)

import argparse
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.random as jr
from diffrax import SaveAt
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit

from adaptive_snn.simulation_configs.single_synapse import (
    SingleSynapseParams,
    build_single_synapse_config,
)
from adaptive_snn.utils.plot_cli import add_output_args
from adaptive_snn.utils.results import load_result, save_results
from adaptive_snn.utils.runner import run_simulation
from adaptive_snn.visualization import plot_noise_STA


def run_or_load(config) -> dict:
    """The saved result of the config, which is simulated and saved first if there is none."""
    path = Path(config.normalized_save_file())
    if not path.exists():
        sol, _ = run_simulation(config)
        save_results(config, sol)
    return load_result(path)


def plot_noise_level_STA(out_dir: Path, show: bool):
    results = []
    key = jr.PRNGKey(15105)
    min_noises = [1e-10, 1e-9, 10e-9]
    for i, noise_level in enumerate(min_noises):
        key = jr.fold_in(key, i)
        config = build_single_synapse_config(
            SingleSynapseParams(
                learned_weight=1.0, noise_floor=noise_level, balance=0.01
            ),
            t1=510,
            key=key,
        )

        save_at = SaveAt(
            ts=jnp.linspace(10, config.t1, int((config.t1 - 10) / config.dt)),
            fn=lambda t, x, args: {
                "S": x.agent_state.network_state.S,
                "V": x.agent_state.network_state.V,
                "perturbations": x.agent_state.network_state.perturbations,
            },
        )
        config.save_at = save_at

        config.save_file = f"results/STA/STA_noise_level_{noise_level:.0e}.npz"

        results.append(run_or_load(config))

    fig = plot_noise_STA(
        [result["S"] for result in results],
        [result["perturbations"] for result in results],
        noise_levels=min_noises,
        neurons_to_plot=jnp.array([0]),
    )
    fig.savefig(out_dir / "STA_noise_level.pdf")
    if show:
        plt.show()
    plt.close(fig)


def plot_STA_voltage_trace(out_dir: Path, show: bool):
    save_at = SaveAt(
        t0=True,
        steps=True,
        fn=lambda t, x, args: {
            "S": x.agent_state.network_state.S,
            "V": x.agent_state.network_state.V,
        },
    )

    key = jr.PRNGKey(26358)

    config = build_single_synapse_config(
        SingleSynapseParams(learned_weight=1.0, noise_floor=0.0), t1=100, key=key
    )
    config.save_at = save_at
    config.save_file = "results/STA_voltage_trace.npz"
    result = run_or_load(config)

    # Get info from first neuron only
    S = result["S"][:, 0]
    V = result["V"][:, 0]

    V_STA = []
    spike_idx = jnp.where(S == 1)[0]
    offset_left = 1000
    offset_right = 100
    print(f"Number of spikes: {len(spike_idx)}")
    for idx in spike_idx:
        start_idx = idx - offset_left
        end_idx = idx + offset_right
        if start_idx >= 0 and end_idx < len(V):
            V_STA.append(V[start_idx:end_idx])

    V_STA = jnp.vstack(V_STA)
    V_mean = jnp.mean(V_STA, axis=0)
    t = jnp.arange(-offset_left, offset_right) * 1e-4  # Convert to seconds

    # Fit exponential
    def exponential(t, A, tau, C):
        return A * jnp.exp(t / tau) + C

    popt, _ = curve_fit(
        exponential,
        t[t < 0],
        V_mean[t < 0],
        p0=(1, 0.01, 0),
        bounds=([-jnp.inf, 1e-6, -jnp.inf], [jnp.inf, jnp.inf, jnp.inf]),
    )
    print(f"Fitted parameters: A={popt[0]}, tau={popt[1]}, C={popt[2]}")
    print(f"Mean voltage 1.8ms before spike: {exponential(-0.0018, *popt)}")

    delta_Vs = [0.5**k for k in range(6, 14)]
    gating = [jnp.exp((exponential(-0.0018, *popt) + 50e-3) / dv) for dv in delta_Vs]
    [print(f"Gating for delta_V={dv}: {g}") for dv, g in zip(delta_Vs, gating)]

    fig = plt.figure()
    plt.plot(t * 1e3, V_mean, c="k", linewidth=2)
    plt.plot(
        t[:offset_left] * 1e3,
        exponential(t[:offset_left], *popt),
        "r--",
        label="Fitted Exponential",
    )
    plt.title("Spike-Triggered Average of Voltage")
    plt.xlabel("Time (ms)")
    plt.ylabel("Voltage (V)")
    fig.savefig(out_dir / "STA_voltage_trace.pdf")
    if show:
        plt.show()
    plt.close(fig)


def plot_perturbation_by_voltage(out_dir: Path, show: bool):
    save_at = SaveAt(
        t0=True,
        steps=True,
        fn=lambda t, x, args: {
            "V": x.agent_state.network_state.V,
            "perturbations": x.agent_state.network_state.perturbations,
        },
    )

    key = jr.PRNGKey(26358)

    config = build_single_synapse_config(
        SingleSynapseParams(learned_weight=1.0, noise_floor=10e-9), t1=500, key=key
    )
    config.save_at = save_at
    config.save_file = "results/STA_perturbation_by_voltage.npz"
    result = run_or_load(config)

    V = result["V"][:, 0]
    perturbations = result["perturbations"][:, 0]

    # Bin the voltage values and compute the mean perturbation for each bin
    num_bins = 100
    bins = jnp.linspace(jnp.min(V), jnp.max(V), num_bins)
    bin_indices = jnp.digitize(V, bins) - 1  # Get bin indices for each voltage value
    mean_perturbations = jnp.array(
        [
            jnp.mean(perturbations[bin_indices == i])
            if jnp.any(bin_indices == i)
            else 0
            for i in range(num_bins)
        ]
    )

    fig = plt.figure()
    plt.plot(bins, mean_perturbations, c="k", linewidth=1)
    plt.xlabel("Voltage (V)")
    plt.ylabel("Perturbation")
    fig.savefig(out_dir / "STA_perturbation_by_voltage.pdf")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_output_args(parser, default_out_dir=Path("figures"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # plot_noise_level_STA(args.out_dir, args.show)
    # plot_STA_voltage_trace(args.out_dir, args.show)
    plot_perturbation_by_voltage(args.out_dir, args.show)

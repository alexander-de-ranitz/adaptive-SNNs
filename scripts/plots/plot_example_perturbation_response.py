"""Example of the voltage response of a single neuron to a single conductance pulse, at three distances to threshold.

Two neurons receive identical inputs and start from the same state. Neuron 0 is the noiseless reference;
neuron 1 receives one excitatory conductance pulse of PULSE_AMPLITUDE during one time step. The voltages are identical
up to the pulse, diverge after it, and converge again as the difference decays.

To vary the distance to threshold, both neurons receive a persistent excitatory conductance offset, which shifts their
equilibrium voltage while the input-driven fluctuations stay the same. The offset is switched on SETTLE_TIME before the
plotted window, so the voltage has settled at its new level when the window starts. A sweep over offsets (all with
identical inputs) is used to select three cases:
    1. the neurons stay far below threshold,
    2. the perturbed neuron comes close to threshold, but neither neuron fires,
    3. the perturbed neuron fires, but the reference neuron does not.
The pulse is placed PULSE_LEAD before the highest voltage peak of an unperturbed reference run, so that the peak right
after the pulse is the one that approaches threshold.

Same set-up as scripts/snellius/assumption_verification/run.py, but for one pulse per simulation.
"""

import jax

jax.config.update("jax_enable_x64", True)

import argparse
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from diffrax import SaveAt
from matplotlib import pyplot as plt

from adaptive_snn.models.networks import LIFNetwork, LIFState
from adaptive_snn.simulation_configs.single_synapse import (
    SingleSynapseParams,
    build_single_synapse_config,
)
from adaptive_snn.utils.runner import run_batched_simulation, run_simulation
from adaptive_snn.utils.save_helper import save_part_of_state

PULSE_AMPLITUDE = 30e-9  # 30 nS, applied to neuron 1 only
OUTPUT_PATH = Path("figures/example_perturbation_response")

THRESHOLD = LIFNetwork.firing_threshold
G_OFFSETS = np.arange(-25e-9, 30e-9, 0.05e-9)  # Swept persistent E conductance offsets
FAR_MARGIN = 7e-3  # Case 1: post-pulse peak of the perturbed neuron closest to this far below threshold
NEAR_MARGIN = 1.5e-3  # Case 2: post-pulse peak of the perturbed neuron closest to this far below threshold

SETTLE_TIME = (
    10e-3  # Time the conductance offset is on before the plotted window starts
)
PRE_PULSE = 10e-3  # Plotted time before the pulse
POST_PULSE = 15e-3  # Plotted time after the pulse
PULSE_LEAD = 1e-3  # The pulse is applied this long before the voltage peak
SEARCH_TIME = (
    0.5  # Duration of the unperturbed run in which the voltage peak is searched for
)


class SinglePulseNetwork(LIFNetwork):
    """LIF network of noiseless, unconnected neurons with a persistent E conductance offset of args["g_offset"],
    where neuron i additionally receives a conductance pulse of args["pulse_amps"][i] during step args["pulse_step"].

    The offset and pulse are applied after this step's input spikes are added to G, so the clipping of the total E
    conductance at zero is resolved here and the stored perturbation is the applied one.
    """

    def compute_desired_noise_std(self, t, state: LIFState, args):
        return jnp.zeros((self.N_neurons,))

    def pre_step_update(self, t, state: LIFState, args, input_spikes):
        state = super().pre_step_update(t, state, args, input_spikes)
        step = jnp.rint(t / self.dt).astype(int)

        W_clean = jnp.where(jnp.isnan(state.W), 0.0, state.W)
        synaptic_E_conductances = (W_clean * state.G) @ self.excitatory_mask
        requested = args["g_offset"] + jnp.where(
            step == args["pulse_step"], args["pulse_amps"], 0.0
        )
        applied = (
            jnp.maximum(synaptic_E_conductances + requested, 0.0)
            - synaptic_E_conductances
        )
        return eqx.tree_at(lambda s: s.perturbations, state, applied)

    def drift(self, t, state: LIFState, args, RPE=jnp.zeros(1)):
        d_state = super().drift(t, state, args, RPE)
        # Keep the perturbations fixed within a step, so the saved value is the applied one
        return eqx.tree_at(
            lambda s: s.perturbations, d_state, jnp.zeros_like(state.perturbations)
        )


def make_config(key, t0, t1, save_at, pulse_step=-1, g_offset=0.0, balance=jnp.nan):
    """Config of two neurons with identical inputs, drawn from key per absolute time step (so the inputs of a run
    started at t0 > 0 continue those of a run started at 0 with the same key). pulse_step = -1 means no pulse."""
    config = build_single_synapse_config(
        SingleSynapseParams(
            N_neurons=2,
            background_weight=1.0,
            learned_weight=1.0,
            noise_floor=0.0,
            balance=balance,
        ),
        t1=t1,
        network_cls=SinglePulseNetwork,
        key=key,
    )
    config.t0 = t0
    config.save_at = save_at
    config.additional_args["pulse_amps"] = jnp.array([0.0, PULSE_AMPLITUDE])
    config.additional_args["pulse_step"] = jnp.asarray(pulse_step)
    config.additional_args["g_offset"] = jnp.asarray(g_offset)
    return config


def final_state(config, y0=None):
    config.save_at = SaveAt(
        t1=True, fn=lambda t, x, args: save_part_of_state(x, S=True)
    )
    sol, _ = run_simulation(
        config,
        save_results=False,
        load_if_exists=False,
        return_final_state=True,
        y0=y0,
    )
    return sol.ys[1]


def save_V_S(t, x, args):
    s = x.agent_state.network_state
    return s.V, s.S


def find_pulse_step(key, y0, dt) -> int:
    """Pulse step PULSE_LEAD before the highest voltage peak of an unperturbed run, leaving room for the settling
    time and plotted window around it."""
    config = make_config(
        key, 0.0, SEARCH_TIME, SaveAt(t0=True, steps=True, fn=save_V_S)
    )
    sol, _ = run_simulation(config, save_results=False, load_if_exists=False, y0=y0)
    V = np.asarray(sol.ys[0])[
        :, 0
    ]  # Index k: state after step k (index 0: initial state)
    lead = round(PULSE_LEAD / dt)
    first = round((SETTLE_TIME + PRE_PULSE) / dt) + lead
    last = round((SEARCH_TIME - POST_PULSE) / dt)
    peak = first + int(np.argmax(V[first:last]))
    return peak - lead


def simulate_offsets(
    key, y0, g_offsets: np.ndarray, dt: float, pulse_shift: float = 0.0
) -> dict:
    """Simulate around the pulse with each conductance offset, switched on SETTLE_TIME before the plotted window.
    All simulations receive identical inputs. The pulse is shifted by pulse_shift (s) from its automatic position."""
    pulse_step = find_pulse_step(key, y0, dt)
    start_step = pulse_step - round((SETTLE_TIME + PRE_PULSE) / dt)
    n_steps = round((SETTLE_TIME + PRE_PULSE + POST_PULSE) / dt)
    t0, t1 = start_step * dt, (start_step + n_steps) * dt

    # State at the start of the settling period, without offset
    start_state = final_state(make_config(key, 0.0, t0, None), y0=y0)

    # Shift only the pulse; the simulated (and plotted) window stays put, so the traces themselves do not move
    shift_steps = round(pulse_shift / dt)
    if not -PRE_PULSE / dt <= shift_steps < POST_PULSE / dt:
        raise ValueError(
            f"pulse_shift must lie in [-{PRE_PULSE * 1e3:g}, {POST_PULSE * 1e3:g}) ms"
        )
    pulse_step += shift_steps

    configs = [
        make_config(
            key,
            t0,
            t1,
            SaveAt(t0=True, steps=True, fn=save_V_S),
            pulse_step=pulse_step,
            g_offset=g_offset,
        )
        for g_offset in g_offsets
    ]
    sols, _ = run_batched_simulation(
        configs,
        save_results=False,
        load_if_exists=False,
        y0s=[start_state] * len(g_offsets),
    )
    # Index k: state after step start_step + k (index 0: initial state)
    V, S = (np.asarray(leaf)[:, : n_steps + 1] for leaf in sols.ys)
    return {
        "V": V,  # (offset, saved step, neuron)
        "S": S,
        "g_offsets": g_offsets,
        "pulse_idx": pulse_step
        - start_step,  # Index of the state at the start of the pulse step
        "window_start_idx": round(SETTLE_TIME / dt),
    }


def select_cases(results: dict) -> dict[str, int]:
    """Indices of the offsets for the three cases (see module docstring)."""
    V, S, p = results["V"], results["S"], results["pulse_idx"]
    n_spikes = S.sum(axis=1)  # (offset, neuron)
    peak_after_pulse = V[:, p + 1 :, 1].max(axis=1)  # Perturbed neuron
    silent = (n_spikes == 0).all(axis=1)
    fires_only_perturbed = (
        (n_spikes[:, 0] == 0)
        & (S[:, : p + 1, 1].sum(axis=1) == 0)
        & (n_spikes[:, 1] > 0)
    )
    if not silent.any() or not fires_only_perturbed.any():
        raise RuntimeError(
            "Offset sweep contains no silent or no perturbed-only spiking case"
        )

    def closest_silent(target):
        distance = np.where(silent, np.abs(peak_after_pulse - target), np.inf)
        return int(np.argmin(distance))

    g_offsets = results["g_offsets"]
    fire_idx = np.flatnonzero(fires_only_perturbed)
    cases = {
        "Far from threshold": closest_silent(THRESHOLD - FAR_MARGIN),
        "Close to threshold": closest_silent(THRESHOLD - NEAR_MARGIN),
        # Lower quarter of the range, so that the reference stays visibly below threshold
        "Pulse causes a spike": int(fire_idx[len(fire_idx) // 4]),
    }
    print(
        f"Offsets where only the perturbed neuron fires: "
        f"{g_offsets[fire_idx[0]] * 1e9:.2f} to {g_offsets[fire_idx[-1]] * 1e9:.2f} nS"
    )
    w = results["window_start_idx"]
    for name, i in cases.items():
        print(
            f"{name}: offset {g_offsets[i] * 1e9:+.2f} nS, "
            f"mean V (reference, plotted window) {V[i, w:, 0].mean() * 1e3:.2f} mV, "
            f"post-pulse peak (perturbed) {peak_after_pulse[i] * 1e3:.2f} mV, "
            f"spikes (ref, perturbed) {tuple(int(n) for n in n_spikes[i])}"
        )
    return cases


def plot(rows: list[tuple[int, dict, dict[str, int]]], dt: float, save_path: Path):
    """Plot the three cases of each (seed, results, cases) row, one row per seed."""
    style = {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
    traces = [
        ("Reference", dict(color="tab:blue", lw=1.5)),
        (
            "Perturbed",
            dict(color="tab:blue", lw=1.5, linestyle=(0, (2, 0.4))),
        ),
    ]
    with plt.rc_context(style):
        fig, axes = plt.subplots(
            len(rows),
            3,
            figsize=(6.5, 1.6 * len(rows)),
            sharey="row",
            squeeze=False,
        )
        for ax_row, (seed, results, cases) in zip(axes, rows):
            w, p = results["window_start_idx"], results["pulse_idx"]
            # The state at index k is at the end of step k - 1; time relative to the start of the pulse step
            t = (np.arange(results["V"].shape[1]) - p) * dt
            for ax, i in zip(ax_row, cases.values()):
                for n, (label, kwargs) in enumerate(traces):
                    # Show spikes as a vertical line from the pre-spike voltage up to 0 mV
                    # V_plot = np.where(
                    #     results["S"][i, :, n] > 0, jnp.nan, results["V"][i, :, n] * 1e3
                    # )
                    V_plot = results["V"][i, :, n] * 1e3
                    ax.plot(t[w:], V_plot[w:], label=label, **kwargs)
                    spike_times = t[results["S"][i, :, n] > 0]
                    ax.vlines(spike_times, ymin=-49, ymax=0.0, **kwargs)
                ax.axhline(THRESHOLD * 1e3, color="grey", lw=0.5, linestyle="--")
                ax.set_xticks([])
                ax.set_yticks([])
            ax_row[0].set_ylabel(f"Seed {seed}" if len(rows) > 1 else "V")
            # Clip the spike lines just above threshold. Some small whitespace below lowest V
            # results["V"] holds the whole offset sweep, so take the minimum over the plotted cases only
            V_min = results["V"][list(cases.values()), w:, :].min() * 1e3
            ax_row[0].set_ylim(top=THRESHOLD * 1e3 + 3, bottom=V_min - 2)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0)
        )

        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
        fig.savefig(save_path.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.01)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0],
        help="One row per seed, to pick a nice-looking example",
    )
    parser.add_argument("--warmup_time", type=float, default=10.0)
    parser.add_argument(
        "--pulse_shift",
        type=float,
        default=0.0,
        help="Shift (ms) of the pulse relative to its automatic position, PULSE_LEAD before the voltage peak. "
        "The inputs and the plotted window are unaffected.",
    )
    parser.add_argument("--output", type=str, default=str(OUTPUT_PATH))
    args = parser.parse_args()

    rows = []
    for seed in args.seeds:
        print(f"Seed {seed}:")
        warmup_key, sim_key = jr.split(jr.PRNGKey(seed))
        # Warm up to reach a steady state (I weights balanced, filters settled). I weights are frozen afterwards.
        warmup_config = make_config(
            warmup_key, 0.0, args.warmup_time, None, balance=0.01
        )
        dt = warmup_config.dt
        y0 = final_state(warmup_config)

        results = simulate_offsets(sim_key, y0, G_OFFSETS, dt, args.pulse_shift * 1e-3)
        try:
            cases = select_cases(results)
        except RuntimeError as e:
            print(f"  Skipped: {e}")
            continue
        rows.append((seed, results, cases))
    plot(rows, dt, Path(args.output))

"""The single synapse task: its hyperparameters (SingleSynapseParams) and the simulation config built from them.

Unconnected neurons that all receive the same three Poisson inputs: background E and I inputs, and a low-rate input to
the synapse to be learned. Weights are frozen (lr = 0) and there is no reward prediction (RPE = reward). Every spike of
the network output increments the reward, which decays exponentially. The input spike trains are drawn from
args["input_key"], such that batched runs can each receive their own inputs.
"""

from dataclasses import dataclass

import jax

jax.config.update(
    "jax_enable_x64", True
)  # Enable 64-bit precision for better numerical stability

import jax.random as jr
from diffrax import SaveAt
from jax import numpy as jnp
from jaxtyping import Array

from adaptive_snn.models.environments import SingleSynapseLearningEnv
from adaptive_snn.models.networks import AbstractNeuronModel, GatedLIFNetwork
from adaptive_snn.utils.config import SimulationConfig


@dataclass(frozen=True)
class SingleSynapseParams:
    seed: int = 0
    N_neurons: int | None = None  # Default 1; not to be set when twin=True
    # If True, simulate two neurons with identical inputs, weights and initial state, of which only neuron 0 is
    # perturbed. The network output (and thus the reward) is the spike train of neuron 0 minus that of its
    # unperturbed twin, such that the RPE equals the causal effect of the perturbations on the reward. Balancing
    # should then remain disabled, as it would make the twin drift away from neuron 0.
    twin: bool = False
    # Poisson input rates (Hz): background E, background I, and the synapse to be learned
    rates: tuple[float, float, float] = (4990.0, 1250.0, 10.0)
    background_weight: float = 1.0  # Weight of the background E synapse
    I_to_E_ratio: float = 8.0  # Background I weight relative to the background E weight
    learned_weight: float = 0.0  # Weight of the synapse to be learned
    noise_floor: float = 1e-9  # Std of the perturbations (the noise is not scaled with the input variance)
    balance: float = jnp.nan  # Target E/I balance; NaN disables balancing
    # Rate at which the I weights reach the target balance (None: network default)
    balance_rate: float | None = None
    # Network parameters; None keeps the network default
    tau_eligibility: float | None = None
    tau_spike_filter: float | None = None
    delta_V: float | None = None
    dt: float = 1e-4
    tau_reward: float = 0.01


def build_single_synapse_config(
    params: SingleSynapseParams,
    *,
    t1: float,
    network_cls: type[AbstractNeuronModel] = GatedLIFNetwork,
    key: Array | None = None,
) -> SimulationConfig:
    """Config of the single synapse task. key overrides jr.PRNGKey(params.seed), e.g. for keys derived from the seed;
    it is split into the simulation key and the input key."""
    p = params
    if p.twin and p.N_neurons not in (None, 2):
        raise ValueError(
            f"twin=True simulates exactly 2 neurons, got N_neurons={p.N_neurons}"
        )
    N_neurons = 2 if p.twin else (1 if p.N_neurons is None else p.N_neurons)
    rates = jnp.array(p.rates)
    N_inputs = len(p.rates)
    dt = p.dt
    key = jr.PRNGKey(p.seed) if key is None else key
    key, input_key = jr.split(key)

    def input_spike_fn(t, x, args):
        step_idx = jnp.asarray(jnp.rint(t / dt), dtype=jnp.int64)
        spikes = jr.poisson(
            jr.fold_in(args["input_key"], step_idx), rates * dt, shape=(1, N_inputs)
        )
        return jnp.tile(spikes, (N_neurons, 1))

    if p.twin:
        network_output_fn = lambda t, agent_state, args, env_state: jnp.atleast_1d(
            agent_state.network_state.S[0] - agent_state.network_state.S[1]
        )
        use_noise = jnp.array([True, False])
    else:
        network_output_fn = lambda t, agent_state, args, env_state: jnp.atleast_1d(
            agent_state.network_state.S[0]
        )
        use_noise = jnp.array([True] * N_neurons)

    additional_args = {"input_key": input_key}
    get_balance_rate = None  # Network default
    if p.balance_rate is not None:
        # The rate is read from args (rather than fixed in the function), such that batched runs can differ in rate
        additional_args["balance_rate"] = jnp.asarray(p.balance_rate)
        get_balance_rate = lambda t, state, args: args["balance_rate"]

    network_kwargs = {
        "tau_eligibility": p.tau_eligibility,
        "tau_spike_filter": p.tau_spike_filter,
    }

    return SimulationConfig(
        params=params,
        network_cls=network_cls,
        base_network_kwargs={k: v for k, v in network_kwargs.items() if v is not None},
        N_neurons=N_neurons,
        N_inputs=N_inputs,
        input_types=jnp.array([1, 0, 1]),
        initial_weight_matrix=jnp.tile(
            jnp.array(
                [jnp.nan] * N_neurons
                + [
                    p.background_weight,
                    p.I_to_E_ratio * p.background_weight,
                    p.learned_weight,
                ]
            ),
            (N_neurons, 1),
        ),
        mean_synaptic_delay=0.0,
        t0=0.0,
        t1=t1,
        dt=dt,
        actor_warmup_time=0.0,
        lr=0.0,
        balance=p.balance,
        get_balance_rate=get_balance_rate,
        noise_floor=p.noise_floor,
        noise_scaling_factor=0.0,
        use_noise=use_noise,
        delta_V=p.delta_V,
        key=key,
        save_at=SaveAt(t1=True),
        network_output_fn=network_output_fn,
        input_spike_fn=input_spike_fn,
        additional_args=additional_args,
        environment_model=SingleSynapseLearningEnv,
        environment_kwargs={"tau_reward": p.tau_reward, "reward_dim": 1},
        reward_fn=lambda t, x, args: x.environment_state.reward,
        RPE_fn=lambda t, x, args, reward: reward,
    )

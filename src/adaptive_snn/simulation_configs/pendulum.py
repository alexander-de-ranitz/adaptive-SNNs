from dataclasses import dataclass, replace

import equinox as eqx
import jax

jax.config.update("jax_enable_x64", True)
import jax.random as jr
from jax import numpy as jnp
from jaxtyping import Array

from adaptive_snn.models import SystemState
from adaptive_snn.models.environments import PendulumEnvironment
from adaptive_snn.models.networks import (
    EligibilityLIFNetwork,
    GatedLIFNetwork,
    ZeroMeanRPEEligibilityLIFNetwork,
    ZeroMeanRPEGatedLIFNetwork,
)
from adaptive_snn.models.reward_prediction import LinearReadoutCritic
from adaptive_snn.utils.config import SimulationConfig
from adaptive_snn.utils.encoding import poisson_grid_encoding


@dataclass(frozen=True)
class PendulumParams:
    """Hyperparameters of the pendulum actor-critic task (see build_pendulum_config).

    The defaults are the settings of the main experiment (scripts/snellius/pendulum_main). Experiments only list the
    parameters in which they differ, e.g. replace(PendulumParams(), lr=500.0, seed=10101).
    """

    seed: int = 0  # Sets the network structure, the input spikes, the noise and the environment resets

    # Network
    N_neurons: int = 1000
    # The first output_fraction of neurons (min 2) are the output population
    output_fraction: float = 0.2
    # Scales the output, so that it doesn't produce excessively large torques
    agent_output_scaling: float = 0.25
    connection_prob_E: float = 0.1
    connection_prob_I: float = 0.2
    initial_rec_weight: float = 2.5
    rec_weight_std: float = 0.2
    initial_input_weight: float = 2.5
    mean_synaptic_delay: float = 1.5e-3
    tau_spike_filter: float = 0.1
    dt: float = 1e-4

    # Exploration noise and learning rule
    noise: bool = True
    noise_floor: float = 20e-9
    # Learning rule: the gated rule ("GatedLIFNetwork") or the ungated rule ("EligibilityLIFNetwork")
    network: str = "GatedLIFNetwork"
    # Gating steepness delta_V = 2^delta_V_exponent of the gated rule; inf gives the spike-gated rule. None for the
    # ungated rule
    delta_V_exponent: float | None = -11
    # Centering of the gated eligibility: subtract the running mean of each neuron's gated perturbation. None for the
    # ungated rule
    centering: bool | None = True
    lr: float = 0.0
    # If True, the I weights are learned as well
    learn_I_weights: bool = False
    actor_warmup_time: float = 300.0
    # If given, the actor learns from the RPE minus its running mean with this time constant (s), i.e. a zero-mean RPE.
    # The critic always learns from the uncentered RPE. None: the actor learns from the uncentered RPE
    tau_actor_RPE_mean: float | None = None

    # Critic
    critic_lr: float = 0.05
    critic_warmup_time: float = 10.0
    critic_tau_filtered_input: float = 0.1
    # Time constant of the TD discount: gamma = 1 - dt / tau_discount
    tau_discount: float = 0.1

    # E/I balance: the balance rate decays linearly from balance_rate_start to final_balance_rate in
    # balance_rate_decay_time
    balance: float = 0.01
    tau_charge: float = 1.0
    balance_rate_start: float = 15.0
    balance_rate_decay_time: float = 100.0
    final_balance_rate: float = 0.1

    # Input encoding: Poisson neurons with Gaussian tuning curves on a grid over (angle, angular velocity)
    encoding_grid_shape: tuple[int, int] = (16, 16)
    input_rate: float = 60.0  # Mean rate per encoding neuron (Hz)

    # Environment: initial states are drawn uniformly from +- init_*; an episode ends when a max_* is exceeded
    init_angle_deg: float = 5.0
    init_angular_velocity_deg: float = 10.0
    max_angle_deg: float = 30.0
    max_angular_velocity_deg: float = 90.0
    max_episode_time: float = 2.0
    # The pendulum is held at its initial state at the start of every episode
    env_warmup_time: float = 0.25

    def __post_init__(self):
        if self.network == "GatedLIFNetwork":
            if self.delta_V_exponent is None:
                raise ValueError("The gated rule needs a delta_V_exponent")
            if not isinstance(self.centering, bool):
                raise ValueError(
                    f"centering must be True or False, got {self.centering!r}"
                )
        elif self.network == "EligibilityLIFNetwork":
            if self.delta_V_exponent is not None or self.centering is not None:
                raise ValueError(
                    "delta_V_exponent and centering only apply to the gated rule: set them to None for the ungated rule"
                )
        else:
            raise ValueError(
                f'network must be "GatedLIFNetwork" or "EligibilityLIFNetwork", got {self.network!r}'
            )

    @property
    def N_inputs(self) -> int:
        return self.encoding_grid_shape[0] * self.encoding_grid_shape[1]

    @property
    def max_angle(self) -> float:
        return self.max_angle_deg * jnp.pi / 180

    @property
    def max_angular_velocity(self) -> float:
        return self.max_angular_velocity_deg * jnp.pi / 180

    @property
    def init_angle(self) -> float:
        return self.init_angle_deg * jnp.pi / 180

    @property
    def init_angular_velocity(self) -> float:
        return self.init_angular_velocity_deg * jnp.pi / 180


def without_plasticity(params: PendulumParams) -> PendulumParams:
    """The same network with all plasticity (actor, critic and E/I balance) switched off."""
    return replace(
        params,
        lr=0.0,
        critic_lr=0.0,
        balance_rate_start=0.0,
        final_balance_rate=0.0,
    )


def build_pendulum_config(
    params: PendulumParams, *, t1: float, t0: float = 0.0
) -> SimulationConfig:
    p = params
    dt = p.dt
    N_inputs = p.N_inputs
    total_input_rate = N_inputs * p.input_rate
    gamma = 1 - dt / p.tau_discount

    key, spike_key, env_key = jr.split(jr.PRNGKey(p.seed), 3)
    env_kwargs = {
        "initial_angle_range": (-p.init_angle, p.init_angle),
        "initial_angular_velocity_range": (
            -p.init_angular_velocity,
            p.init_angular_velocity,
        ),
        "max_allowed_angle": p.max_angle,
        "max_allowed_angular_velocity": p.max_angular_velocity,
        "max_episode_time": p.max_episode_time,
    }
    env = PendulumEnvironment(key=env_key, **env_kwargs)

    def input_spike_fn(t, x: SystemState, args):
        step_idx = jnp.asarray(jnp.rint((t) / dt), dtype=jnp.int64)
        current_key = jr.fold_in(args["spike_key"], step_idx)

        rates = poisson_grid_encoding(
            x.environment_state[:2],  # Only encode the angle and angular velocity
            grid_shape=p.encoding_grid_shape,
            total_rate=total_input_rate,
            grid_range=[
                (-env.max_allowed_angle, env.max_allowed_angle),
                (-env.max_allowed_angular_velocity, env.max_allowed_angular_velocity),
            ],
        ).flatten()

        # Spikes of the encoding population, shape (N_inputs,), broadcast to all neurons of the recurrent population
        return jr.poisson(current_key, rates * dt)

    def critic_input_fn(t, x, args, input_spikes, env_state):
        return input_spikes

    # The first half of the output population codes for left torque, the second half for right torque
    output_pop = jnp.arange(
        jnp.max(jnp.array([jnp.round(p.N_neurons * p.output_fraction).astype(int), 2]))
    )
    left = output_pop[: output_pop.size // 2]
    right = output_pop[output_pop.size // 2 :]

    def network_output_fn(t, agent_state, args, env_state):
        rates = agent_state.network_state.filtered_spike_trains
        return (rates[left].mean() - rates[right].mean()).reshape(
            (1,)
        ) * p.agent_output_scaling

    def reward_fn(t, x: SystemState, args):
        return env.reward_fn(t, x.environment_state, args, x.agent_output)

    def get_balance_rate(t, state, args):
        # The final rate is read from args (rather than fixed here), such that it is batchable
        return jnp.max(
            jnp.array(
                [
                    p.balance_rate_start
                    - t * p.balance_rate_start / p.balance_rate_decay_time,
                    args["balance_rate"],
                ]
            )
        )

    if p.network == "EligibilityLIFNetwork":
        network_cls, delta_V = EligibilityLIFNetwork, None
    elif p.delta_V_exponent == jnp.inf:
        network_cls, delta_V = GatedLIFNetwork, jnp.asarray(jnp.inf)
    else:
        network_cls = GatedLIFNetwork
        delta_V = jnp.asarray(
            jnp.power(jnp.float64(2), jnp.float64(p.delta_V_exponent))
        )
    network_kwargs = {"tau_spike_filter": jnp.asarray(p.tau_spike_filter)}
    if p.tau_actor_RPE_mean is not None:
        network_cls = {
            EligibilityLIFNetwork: ZeroMeanRPEEligibilityLIFNetwork,
            GatedLIFNetwork: ZeroMeanRPEGatedLIFNetwork,
        }[network_cls]
        network_kwargs["tau_mean_RPE"] = jnp.asarray(p.tau_actor_RPE_mean)

    return SimulationConfig(
        params=params,
        network_cls=network_cls,
        base_network_kwargs=network_kwargs,
        N_neurons=p.N_neurons,
        N_inputs=N_inputs,
        balance=p.balance,
        connection_prob_E=p.connection_prob_E,
        connection_prob_I=p.connection_prob_I,
        initial_input_weight=p.initial_input_weight,
        rec_weight_std=p.rec_weight_std,
        initial_rec_weight=p.initial_rec_weight,
        input_types=jnp.ones((N_inputs,), dtype=bool),
        fully_connected_input=False,
        t0=t0,
        t1=t1,
        dt=dt,
        lr=jnp.asarray(p.lr),
        critic_lr=p.critic_lr,
        mean_synaptic_delay=p.mean_synaptic_delay,
        noise_scaling_factor=0.0,
        noise_floor=jnp.asarray(p.noise_floor),
        use_noise=jnp.array([p.noise]),
        learn_I_weights=p.learn_I_weights,
        actor_warmup_time=p.actor_warmup_time,
        critic_warmup_time=p.critic_warmup_time,
        key=key,
        additional_args={
            "spike_key": spike_key,
            "subtract_mean_perturbation": jnp.asarray(bool(p.centering)),
            "balance_rate": jnp.asarray(p.final_balance_rate),
        },
        network_output_fn=network_output_fn,
        network_output_shape=(1,),
        input_spike_fn=input_spike_fn,
        reward_fn=reward_fn,
        environment_model=PendulumEnvironment,
        environment_kwargs={"key": env_key, **env_kwargs},
        reward_prediction_model=LinearReadoutCritic,
        reward_predictor_kwargs={
            "input_dim": N_inputs,
            "pre_trained_weights": None,
            "tau_filtered_input": p.critic_tau_filtered_input,
        },
        delta_V=delta_V,
        critic_input_fn=critic_input_fn,
        get_balance_rate=get_balance_rate,
        tau_charge=jnp.asarray(p.tau_charge),
        env_warmup_fn=lambda t, env_state, args: jnp.asarray(
            env_state[2] < p.env_warmup_time
        ),
        RPE_fn=lambda t, x, args, reward: reward
        - x.reward_predictor_state.previous_value
        + gamma * x.reward_predictor_state.value,
        episode_end_fn=lambda t, x, args: jnp.any(
            jnp.abs(x.environment_state)
            > jnp.array(
                [
                    env.max_allowed_angle,
                    env.max_allowed_angular_velocity,
                    env.max_episode_time,
                ]
            )
        ),
    )


class PendulumTrainingRecord(eqx.Module):
    """Summary of the network and task state, saved during training (see make_training_save_fn)."""

    mean_V: Array
    mean_RPE: Array
    var_RPE: Array
    mean_reward: Array
    mean_balance: Array
    var_balance: Array
    agent_output: Array
    mean_filtered_spikes_L: Array
    mean_filtered_spikes_R: Array
    mean_filtered_spikes_H: Array
    var_filtered_spikes_L: Array
    var_filtered_spikes_R: Array
    var_filtered_spikes_H: Array
    mean_W_actor_input: Array
    mean_W_actor_recurrent: Array
    var_W_actor_input: Array
    var_W_actor_recurrent: Array
    mean_W_critic: Array
    var_W_critic: Array
    W_input_L_minus_R_map: (
        Array  # (grid) mean input weight of left minus right output population
    )
    W_input_H_map: Array  # (grid) mean input weight of the hidden population
    episode_count: Array
    episode_length_sum: Array
    mean_eligibility_input: (
        Array  # Mean eligibility of the input synapses; non-zero values cause drift
    )


def make_training_save_fn(params: PendulumParams):
    """SaveAt fn that saves a PendulumTrainingRecord."""
    N_neurons = params.N_neurons
    encoding_grid_shape = params.encoding_grid_shape

    def save_fn(t, x: SystemState, args):
        total_charge = jnp.abs(x.agent_state.network_state.charge_in) + jnp.abs(
            x.agent_state.network_state.charge_out
        )
        balance = jnp.where(
            (x.agent_state.network_state.charge_in != 0.0)
            & (x.agent_state.network_state.charge_out != 0.0),
            (
                x.agent_state.network_state.charge_in
                + x.agent_state.network_state.charge_out
            )
            / total_charge,
            jnp.nan,
        )
        mean_balance = jnp.nanmean(balance)
        var_balance = jnp.nanvar(balance)
        W_input = x.agent_state.network_state.W[:, N_neurons:]

        # Compute the mean weight for each input neuron to the left, right, and hidden populations
        # This gives a rough idea of the state -> output mapping per population that is learned by the network
        pop_map = lambda rows: jnp.nanmean(W_input[rows], axis=0).reshape(
            encoding_grid_shape
        )
        W_input_L_minus_R_map = pop_map(slice(0, N_neurons // 10)) - pop_map(
            slice(N_neurons // 10, N_neurons // 5)
        )
        W_input_H_map = pop_map(slice(N_neurons // 5, N_neurons))

        return PendulumTrainingRecord(
            mean_RPE=x.agent_state.mean_RPE,
            var_RPE=x.agent_state.var_RPE,
            mean_reward=x.analytics.mean_reward,
            mean_balance=mean_balance,
            var_balance=var_balance,
            agent_output=x.agent_output,
            mean_V=jnp.mean(x.agent_state.network_state.V),
            mean_filtered_spikes_L=jnp.mean(
                x.agent_state.network_state.filtered_spike_trains[
                    0 : int(N_neurons / 10)
                ]
            ),
            mean_filtered_spikes_R=jnp.mean(
                x.agent_state.network_state.filtered_spike_trains[
                    int(N_neurons / 10) : int(N_neurons / 5)
                ]
            ),
            mean_filtered_spikes_H=jnp.mean(
                x.agent_state.network_state.filtered_spike_trains[int(N_neurons / 5) :]
            ),
            var_filtered_spikes_L=jnp.var(
                x.agent_state.network_state.filtered_spike_trains[
                    0 : int(N_neurons / 10)
                ]
            ),
            var_filtered_spikes_R=jnp.var(
                x.agent_state.network_state.filtered_spike_trains[
                    int(N_neurons / 10) : int(N_neurons / 5)
                ]
            ),
            var_filtered_spikes_H=jnp.var(
                x.agent_state.network_state.filtered_spike_trains[int(N_neurons / 5) :]
            ),
            mean_W_actor_input=jnp.nanmean(
                x.agent_state.network_state.W[:, N_neurons:]
            ),
            mean_W_actor_recurrent=jnp.nanmean(
                x.agent_state.network_state.W[:, :N_neurons]
            ),
            var_W_actor_input=jnp.nanvar(x.agent_state.network_state.W[:, N_neurons:]),
            var_W_actor_recurrent=jnp.nanvar(
                x.agent_state.network_state.W[:, :N_neurons]
            ),
            mean_W_critic=jnp.nanmean(x.agent_state.reward_predictor_state.weights),
            var_W_critic=jnp.nanvar(x.agent_state.reward_predictor_state.weights),
            W_input_L_minus_R_map=W_input_L_minus_R_map,
            W_input_H_map=W_input_H_map,
            episode_count=x.analytics.episode_count,
            episode_length_sum=x.analytics.episode_length_sum,
            mean_eligibility_input=jnp.mean(
                x.agent_state.network_state.features.eligibility[:, N_neurons:]
            ),
        )

    return save_fn


class PendulumTraceRecord(eqx.Module):
    """The behaviour of the network at every step (see trace_save_fn)."""

    pendulum_state: Array  # (angle, angular velocity, time in episode)
    spikes: Array
    control_signal: Array
    critic_value: Array


def trace_save_fn(t, x: SystemState, args):
    """SaveAt fn that saves a PendulumTraceRecord."""
    return PendulumTraceRecord(
        pendulum_state=x.environment_state,
        spikes=x.agent_state.network_state.S.astype(jnp.bool_),
        control_signal=x.agent_output,
        critic_value=x.agent_state.reward_predictor_state.value,
    )

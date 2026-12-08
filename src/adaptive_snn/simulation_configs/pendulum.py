"""The pendulum actor-critic task: its hyperparameters (PendulumParams) and the simulation config built from them.

The defaults of PendulumParams are the settings of the main experiment (scripts/snellius/pendulum_main). Experiments
only list the parameters in which they differ, e.g. replace(PendulumParams(), lr=500.0, seed=10101).
"""

from dataclasses import dataclass, replace

import jax

jax.config.update("jax_enable_x64", True)
import jax.random as jr
from jax import numpy as jnp

from adaptive_snn.models import SystemState
from adaptive_snn.models.environments import PendulumEnvironment
from adaptive_snn.models.networks import EligibilityLIFNetwork, GatedLIFNetwork
from adaptive_snn.models.reward_prediction import LinearReadoutCritic
from adaptive_snn.utils.config import SimulationConfig
from adaptive_snn.utils.encoding import poisson_grid_encoding


@dataclass(frozen=True)
class PendulumParams:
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
    noise_floor: float = 5e-9
    # Gating steepness delta_V = 2^delta_V_exponent; inf gives the spike-gated rule and None the ungated rule
    # (EligibilityLIFNetwork)
    delta_V_exponent: float | None = -11
    # Centering of the gated eligibility: "neuron" subtracts the running mean of each neuron's gated perturbation,
    # "none" does not. The ungated rule is not affected.
    centering: str = "neuron"
    lr: float = 0.0
    actor_warmup_time: float = 300.0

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
        if self.centering not in ("neuron", "none"):
            raise ValueError(
                f'centering must be "neuron" or "none", got {self.centering!r}'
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

    if p.delta_V_exponent is None:
        network_cls, delta_V = EligibilityLIFNetwork, None
    elif p.delta_V_exponent == jnp.inf:
        network_cls, delta_V = GatedLIFNetwork, jnp.asarray(jnp.inf)
    else:
        network_cls = GatedLIFNetwork
        delta_V = jnp.asarray(
            jnp.power(jnp.float64(2), jnp.float64(p.delta_V_exponent))
        )

    return SimulationConfig(
        params=params,
        network_cls=network_cls,
        base_network_kwargs={"tau_spike_filter": jnp.asarray(p.tau_spike_filter)},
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
        actor_warmup_time=p.actor_warmup_time,
        critic_warmup_time=p.critic_warmup_time,
        key=key,
        additional_args={
            "spike_key": spike_key,
            "subtract_mean_perturbation": jnp.asarray(p.centering == "neuron"),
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

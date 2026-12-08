import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from adaptive_snn.models.networks import GatedLIFNetwork, SynapseCenteredGatedLIFNetwork

ARGS = {"delta_V": jnp.asarray(2.0**-11)}


def _random_state(network, key):
    """Initial state with random voltages, perturbations, synaptic traces and features."""
    keys = jr.split(key, 5)
    state = network.initial
    N, M = network.N_neurons, network.N_neurons + network.N_inputs
    state = eqx.tree_at(
        lambda s: (s.V, s.perturbations, s.G),
        state,
        (
            jr.uniform(keys[0], (N,), minval=-0.065, maxval=-0.051),
            jr.normal(keys[1], (N,)) * 1e-9,
            jr.uniform(keys[2], (N, M)) * 1e-9,
        ),
    )
    leaves, treedef = jax.tree.flatten(state.features)
    random_leaves = [
        jr.normal(k, leaf.shape)
        for k, leaf in zip(jr.split(keys[3], len(leaves)), leaves)
    ]
    return eqx.tree_at(
        lambda s: s.features, state, jax.tree.unflatten(treedef, random_leaves)
    )


def _network(cls):
    return cls(N_neurons=3, N_inputs=2, dt=1e-4, min_noise_std=1e-9, key=jr.PRNGKey(0))


def test_neuron_centered_eligibility_drift():
    network = _network(GatedLIFNetwork)
    state = _random_state(network, jr.PRNGKey(1))
    x = network.gated_perturbations(0.0, state, ARGS)
    x_mean = state.features.mean_scaled_perturbations
    decay = state.features.eligibility / network.tau_eligibility

    drift = network.compute_feature_drift(0.0, state, ARGS)
    assert jnp.allclose(
        drift.eligibility, network.eligibility_input(x - x_mean, state) - decay
    )
    assert jnp.allclose(
        drift.mean_scaled_perturbations, (x - x_mean) / network.tau_mean_scaled_noise
    )

    uncentered = network.compute_feature_drift(
        0.0, state, {**ARGS, "subtract_mean_perturbation": False}
    )
    assert jnp.allclose(
        uncentered.eligibility, network.eligibility_input(x, state) - decay
    )


def test_synapse_centered_eligibility_drift():
    network = _network(SynapseCenteredGatedLIFNetwork)
    state = _random_state(network, jr.PRNGKey(1))
    u = network.eligibility_input(network.gated_perturbations(0.0, state, ARGS), state)
    u_mean = state.features.mean_eligibility_input

    drift = network.compute_feature_drift(0.0, state, ARGS)
    assert jnp.allclose(
        drift.eligibility,
        u - u_mean - state.features.eligibility / network.tau_eligibility,
    )
    assert jnp.allclose(
        drift.mean_eligibility_input, (u - u_mean) / network.tau_mean_scaled_noise
    )


def test_centering_variants_agree_without_running_means():
    # The rules only differ in the subtracted running mean: with all means zero, their eligibility drifts are equal
    state_key = jr.PRNGKey(2)
    drifts = []
    for cls in (GatedLIFNetwork, SynapseCenteredGatedLIFNetwork):
        network = _network(cls)
        state = _random_state(network, state_key)
        state = eqx.tree_at(
            lambda s: s.features,
            state,
            jax.tree.map(jnp.zeros_like, state.features),
        )
        drifts.append(network.compute_feature_drift(0.0, state, ARGS).eligibility)
    assert jnp.any(drifts[0] != 0.0)
    assert jnp.allclose(drifts[0], drifts[1])

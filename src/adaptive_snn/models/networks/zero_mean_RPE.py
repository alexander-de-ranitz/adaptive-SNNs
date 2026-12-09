from dataclasses import fields
from typing import ClassVar

import equinox as eqx
from jax import numpy as jnp
from jaxtyping import Array

from adaptive_snn.models.networks.eligibility_LIF import (
    Eligibility,
    EligibilityLIFNetwork,
)
from adaptive_snn.models.networks.gated_LIF import GatedEligibility, GatedLIFNetwork


class ZeroMeanRPEEligibility(Eligibility):
    mean_RPE: Array  # Running mean of the RPE, shape (1,)


class ZeroMeanRPEGatedEligibility(GatedEligibility):
    mean_RPE: Array  # Running mean of the RPE, shape (1,)


def _with_mean_RPE(features_cls, features, mean_RPE):
    """features (of the parent network's features class) as features_cls, with the given mean_RPE."""
    return features_cls(
        **{f.name: getattr(features, f.name) for f in fields(features)},
        mean_RPE=mean_RPE,
    )


class _ZeroMeanRPE:
    """Mixin that makes a network learn from a zero-mean RPE: the RPE minus its running mean (time constant
    tau_mean_RPE, a field of the network). The running mean is stored in the features of the parent network.

    While the environment is in warmup (args["env_in_warmup"]), the RPE is clamped to zero by the agent: then the network
    learns from a zero RPE, and the running mean is frozen, so that the clamped zeros are not averaged in.
    """

    features_cls: ClassVar[
        type
    ]  # Features of the parent network, with a mean_RPE field

    def init_features(self):
        return _with_mean_RPE(self.features_cls, super().init_features(), jnp.zeros(1))

    def compute_feature_drift(self, t, state, args):
        # The drift of mean_RPE is set in drift, where the RPE is known
        return _with_mean_RPE(
            self.features_cls,
            super().compute_feature_drift(t, state, args),
            jnp.zeros(1),
        )

    def noise_shape_features(self):
        return _with_mean_RPE(self.features_cls, super().noise_shape_features(), None)

    def drift(self, t, state, args, RPE: Array = jnp.zeros(1)):
        in_warmup = args.get("env_in_warmup", False)
        mean_corrected_RPE = RPE - state.features.mean_RPE
        d_state = super().drift(
            t, state, args, RPE=jnp.where(in_warmup, 0.0, mean_corrected_RPE)
        )
        return eqx.tree_at(
            lambda s: s.features.mean_RPE,
            d_state,
            jnp.where(in_warmup, 0.0, mean_corrected_RPE / self.tau_mean_RPE),
        )


class ZeroMeanRPEEligibilityLIFNetwork(_ZeroMeanRPE, EligibilityLIFNetwork):
    """EligibilityLIFNetwork (ungated rule) that learns from a zero-mean RPE (see _ZeroMeanRPE)."""

    features_cls: ClassVar[type] = ZeroMeanRPEEligibility
    tau_mean_RPE: float = 10.0  # Time constant of the running mean of the RPE


class ZeroMeanRPEGatedLIFNetwork(_ZeroMeanRPE, GatedLIFNetwork):
    """GatedLIFNetwork that learns from a zero-mean RPE (see _ZeroMeanRPE)."""

    features_cls: ClassVar[type] = ZeroMeanRPEGatedEligibility
    tau_mean_RPE: float = 10.0  # Time constant of the running mean of the RPE

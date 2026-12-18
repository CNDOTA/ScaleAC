import functools
from dataclasses import dataclass
from typing import Dict, Tuple

import flax
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax

from scale_rl.agents.base_agent import BaseAgent
from scale_rl.agents.jax_utils.metrics import (
    flatten_intermediates,
    get_dormant_ratio,
    get_feature_norm,
    get_global_norms,
    get_rank,
    get_scaler_statistics,
)
from scale_rl.agents.jax_utils.network import Network, PRNGKey
from scale_rl.agents.simbaV2.simbaV2_network import (
    SimbaV2Actor,
    SimbaV2Critic,
    SimbaV2DoubleCritic,
    SimbaV2Temperature,
)
from scale_rl.agents.simbaV2.simbaV2_update import (
    l2normalize_network,
    update_actor,
    update_critic,
    update_target_network,
    update_temperature,
)
from scale_rl.buffers.base_buffer import Batch

"""
The @dataclass decorator must have `frozen=True` to ensure the instance is immutable,
allowing it to be treated as a static variable in JAX.
"""


@dataclass(frozen=True)
class SimbaV2Config:
    seed: int
    normalize_observation: bool
    normalize_reward: bool
    normalized_g_max: float

    load_only_param: bool
    load_param_key: bool
    load_observation_normalizer: bool
    load_reward_normalizer: bool

    learning_rate_init: float
    learning_rate_end: float
    learning_rate_decay_rate: float
    learning_rate_decay_step: int

    actor_num_blocks: int
    actor_hidden_dim: int
    actor_c_shift: float
    actor_scaler_init: float
    actor_scaler_scale: float
    actor_alpha_init: float
    actor_alpha_scale: float
    actor_bc_alpha: float

    critic_use_cdq: bool
    # ScaleAC's in-target random minimization. critic_num_qs is the ensemble
    # size (2 = stock SimbaV2, i.e. clipped double Q-learning) and
    # critic_num_min is how many of them the target minimizes over. num_min of
    # 0, or num_min >= num_qs, reproduces stock behaviour exactly.
    critic_num_qs: int
    critic_num_min: int
    critic_num_blocks: int
    critic_hidden_dim: int
    critic_c_shift: float
    critic_num_bins: int
    critic_min_v: float
    critic_max_v: float
    critic_scaler_init: float
    critic_scaler_scale: float
    critic_alpha_init: float
    critic_alpha_scale: float

    target_tau: float

    temp_initial_value: float
    temp_target_entropy: float
    temp_target_entropy_coef: float

    gamma: float
    n_step: int

    # ScaleAC components (both disabled by default -> stock SimbaV2).
    # reset_interval is counted in gradient updates, not env steps; the yaml
    # derives it from reset_interval_env_steps * updates_per_interaction_step.
    reset_interval_env_steps: int
    reset_interval: int
    reset_alpha: float
    # Separate interpolation coefficient for the Scaler parameters. SimbaV2
    # splits direction (hyper_dense, kept on the unit sphere) from scale
    # (Scaler, applied before the ReLU); pulling the scales back to init undoes
    # learning rather than restoring plasticity. 1.0 leaves scales untouched,
    # -1.0 means "same as reset_alpha" (the plain ScaleAC behaviour).
    reset_scaler_alpha: float
    # ScaleAC's own implementation (redq/algos/reset_redq_sac.py:304) applies the
    # soft reset to q_net_list only -- it builds an initial_policy_net snapshot
    # and never uses it. Resetting the actor too is a much stronger intervention:
    # the actor is the behaviour policy, so pulling it toward init every
    # reset_interval steps also corrupts the data flowing into the buffer.
    # Default false, which matches the paper; set true to reset both.
    reset_actor: bool
    ras: bool
    ras_a: float
    ras_b: float


@functools.partial(
    jax.jit,
    static_argnames=(
        "observation_dim",
        "action_dim",
        "cfg",
    ),
)
def _init_simbav2_networks(
    observation_dim: int,
    action_dim: int,
    cfg: SimbaV2Config,
) -> Tuple[PRNGKey, Network, Network, Network, Network]:
    fake_observations = jnp.zeros((1, observation_dim))
    fake_actions = jnp.zeros((1, action_dim))

    rng = jax.random.PRNGKey(cfg.seed)
    rng, actor_key, critic_key, temp_key = jax.random.split(rng, 4)

    # When initializing the network in the flax.nn.Module class, rng_key should be passed as rngs.
    actor = Network.create(
        network_def=SimbaV2Actor(
            num_blocks=cfg.actor_num_blocks,
            hidden_dim=cfg.actor_hidden_dim,
            action_dim=action_dim,
            c_shift=cfg.actor_c_shift,
            scaler_init=cfg.actor_scaler_init,
            scaler_scale=cfg.actor_scaler_scale,
            alpha_init=cfg.actor_alpha_init,
            alpha_scale=cfg.actor_alpha_scale,
        ),
        network_inputs={"rngs": actor_key, "observations": fake_observations},
        tx=optax.adam(
            learning_rate=optax.linear_schedule(
                init_value=cfg.learning_rate_init,
                end_value=cfg.learning_rate_end,
                transition_steps=cfg.learning_rate_decay_step,
            ),
        ),
    )

    if cfg.critic_use_cdq:
        critic_network_def = SimbaV2DoubleCritic(
            num_blocks=cfg.critic_num_blocks,
            hidden_dim=cfg.critic_hidden_dim,
            c_shift=cfg.critic_c_shift,
            num_bins=cfg.critic_num_bins,
            min_v=cfg.critic_min_v,
            max_v=cfg.critic_max_v,
            scaler_init=cfg.critic_scaler_init,
            scaler_scale=cfg.critic_scaler_scale,
            alpha_init=cfg.critic_alpha_init,
            alpha_scale=cfg.critic_alpha_scale,
            num_qs=cfg.critic_num_qs,
        )
    else:
        critic_network_def = SimbaV2Critic(
            num_blocks=cfg.critic_num_blocks,
            hidden_dim=cfg.critic_hidden_dim,
            c_shift=cfg.critic_c_shift,
            num_bins=cfg.critic_num_bins,
            min_v=cfg.critic_min_v,
            max_v=cfg.critic_max_v,
            scaler_init=cfg.critic_scaler_init,
            scaler_scale=cfg.critic_scaler_scale,
            alpha_init=cfg.critic_alpha_init,
            alpha_scale=cfg.critic_alpha_scale,
        )

    critic = Network.create(
        network_def=critic_network_def,
        network_inputs={
            "rngs": critic_key,
            "observations": fake_observations,
            "actions": fake_actions,
        },
        tx=optax.adam(
            learning_rate=optax.linear_schedule(
                init_value=cfg.learning_rate_init,
                end_value=cfg.learning_rate_end,
                transition_steps=cfg.learning_rate_decay_step,
            ),
        ),
    )

    # we set target critic's parameters identical to critic by using same rng.
    target_network_def = critic_network_def
    target_critic = Network.create(
        network_def=target_network_def,
        network_inputs={
            "rngs": critic_key,
            "observations": fake_observations,
            "actions": fake_actions,
        },
        tx=None,
    )

    temperature = Network.create(
        network_def=SimbaV2Temperature(cfg.temp_initial_value),
        network_inputs={
            "rngs": temp_key,
        },
        tx=optax.adam(
            learning_rate=optax.linear_schedule(
                init_value=cfg.learning_rate_init,
                end_value=cfg.learning_rate_end,
                transition_steps=cfg.learning_rate_decay_step,
            ),
        ),
    )

    # l2-normalize the network after initialization
    actor = l2normalize_network(actor)
    critic = l2normalize_network(critic)
    target_critic = l2normalize_network(target_critic)

    return rng, actor, critic, target_critic, temperature


@jax.jit
def _sample_simbav2_actions(
    rng: PRNGKey,
    actor: Network,
    observations: jnp.ndarray,
    temperature: float = 1.0,
) -> Tuple[PRNGKey, jnp.ndarray]:
    rng, key = jax.random.split(rng)
    dist, _ = actor(observations=observations, temperature=temperature)
    actions = dist.sample(seed=key)

    return rng, actions


@functools.partial(
    jax.jit,
    static_argnames=(
        "gamma",
        "n_step",
        "critic_use_cdq",
        "critic_min_v",
        "critic_max_v",
        "critic_num_bins",
        "critic_num_min",
        "target_tau",
        "temp_target_entropy",
        "actor_bc_alpha",
    ),
)
def _update_simbav2_networks(
    rng: PRNGKey,
    actor: Network,
    critic: Network,
    target_critic: Network,
    temperature: Network,
    batch: Batch,
    gamma: float,
    n_step: int,
    actor_bc_alpha: float,
    critic_use_cdq: bool,
    critic_min_v: float,
    critic_max_v: float,
    critic_num_bins: int,
    critic_num_min: int,
    target_tau: float,
    temp_target_entropy: float,
) -> Tuple[PRNGKey, Network, Network, Network, Network, Dict[str, float]]:
    rng, actor_key, critic_key = jax.random.split(rng, 3)

    new_actor, actor_info = update_actor(
        key=actor_key,
        actor=actor,
        critic=critic,
        temperature=temperature,
        batch=batch,
        use_cdq=critic_use_cdq,
        bc_alpha=actor_bc_alpha,
        num_min=critic_num_min,
    )

    new_temperature, temperature_info = update_temperature(
        temperature=temperature,
        entropy=actor_info["actor/entropy"],
        target_entropy=temp_target_entropy,
    )

    new_critic, critic_info = update_critic(
        key=critic_key,
        actor=new_actor,
        critic=critic,
        target_critic=target_critic,
        temperature=new_temperature,
        batch=batch,
        use_cdq=critic_use_cdq,
        min_v=critic_min_v,
        max_v=critic_max_v,
        num_bins=critic_num_bins,
        gamma=gamma,
        n_step=n_step,
        num_min=critic_num_min,
    )

    new_target_critic, target_critic_info = update_target_network(
        network=new_critic,
        target_network=target_critic,
        target_tau=target_tau,
    )

    # both updates return their gradients under "_grads"; keep them apart so the
    # actor's are not shadowed by the critic's when the dicts are merged.
    actor_grads = actor_info.pop("_grads", None)
    critic_grads = critic_info.pop("_grads", None)

    info = {
        **actor_info,
        **critic_info,
        **target_critic_info,
        **temperature_info,
        "_grads_actor": actor_grads,
        "_grads_critic": critic_grads,
    }

    return (rng, new_actor, new_critic, new_target_critic, new_temperature, info)


def _is_scale_param(path) -> bool:
    """True for the Scaler / alpha_scaler parameters (SimbaV2's learned scales)."""
    return any("scaler" in str(getattr(entry, "key", entry)) for entry in path)


@jax.jit
def _shrink_and_perturb(
    network: Network,
    init_params: flax.core.FrozenDict,
    alpha: float,
    scaler_alpha: float,
) -> Network:
    """Soft reset: theta <- a * theta + (1 - a) * theta_init.

    Interpolating toward the *stored* initial parameters follows the ScaleAC
    implementation. Two things are specific to SimbaV2:

    - `scaler_alpha` applies to the Scaler parameters, which sit before the ReLU
      and are how the network learns its representation scale. Resetting those
      with the same coefficient as the weights pins the scales at their initial
      values, which is what makes plain S&P harmful here.
    - The re-normalization afterwards has no counterpart in ScaleAC: every
      weight matrix is supposed to live on the unit hypersphere, and a convex
      combination of two points on a sphere is not on it.

    Optimizer state and the target critic are left untouched, as in ScaleAC.
    """

    def _interp(path, p, p_init):
        a = scaler_alpha if _is_scale_param(path) else alpha
        return a * p + (1.0 - a) * p_init

    new_params = jax.tree_util.tree_map_with_path(
        _interp, network.params, init_params
    )
    return l2normalize_network(network.replace(params=new_params))


def _forward_with_intermediates(network: Network, **inputs):
    """Run a network and return its sown activations as {"module/layer": array}."""
    _, state = network.apply(
        {"params": network.params}, **inputs, mutable=["intermediates"]
    )
    return flatten_intermediates(state.get("intermediates", {}))


@jax.jit
def _collect_simbav2_activations(
    rng: PRNGKey,
    actor: Network,
    critic: Network,
    batch: Batch,
):
    rng, key = jax.random.split(rng)
    actor_activs = _forward_with_intermediates(
        actor, observations=batch["observation"]
    )
    dist, _ = actor(observations=batch["observation"])
    actions = dist.sample(seed=key)
    critic_activs = _forward_with_intermediates(
        critic, observations=batch["observation"], actions=actions
    )
    return rng, actor_activs, critic_activs


def _plasticity_metrics(activations: Dict[str, jnp.ndarray], prefix: str) -> Dict:
    """Dormancy on post-ReLU units; rank / norm on the learned representations."""
    post_relu = {k: v for k, v in activations.items() if k.endswith("post_relu")}
    features = {k: v for k, v in activations.items() if k.endswith("feature")}

    info = {}
    if post_relu:
        # tau=0.1 is the ReDo threshold; tau=0.0 counts exactly-zero units
        info.update(get_dormant_ratio(post_relu, prefix=prefix, tau=0.1))
        info.update(get_dormant_ratio(post_relu, prefix=prefix, tau=0.0))
    if features:
        info.update(get_rank(features, prefix=prefix))
        info.update(get_feature_norm(features, prefix=prefix))
    return info


class SimbaV2Agent(BaseAgent):
    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        cfg: SimbaV2Config,
    ):
        """
        An agent that randomly selects actions without training.
        Useful for collecting baseline results and for debugging purposes.
        """

        self._observation_dim = observation_space.shape[-1]
        self._action_dim = action_space.shape[-1]

        cfg["temp_target_entropy"] = cfg["temp_target_entropy_coef"] * self._action_dim

        super(SimbaV2Agent, self).__init__(
            observation_space,
            action_space,
            cfg,
        )

        # map dictionary to dataclass
        self._cfg = SimbaV2Config(**cfg)

        # initialize networks
        (
            self._rng,
            self._actor,
            self._critic,
            self._target_critic,
            self._temperature,
        ) = _init_simbav2_networks(self._observation_dim, self._action_dim, self._cfg)

        # pytree-valued outputs of the last update (gradients), consumed by get_metrics
        self._last_update_aux = {}

        # snapshot for shrink-and-perturb. params are replaced rather than
        # mutated in place, so holding the reference is a valid snapshot.
        self._init_actor_params = self._actor.params
        self._init_critic_params = self._critic.params

        self._reset_scaler_alpha = (
            self._cfg.reset_alpha
            if self._cfg.reset_scaler_alpha < 0
            else self._cfg.reset_scaler_alpha
        )

    def sample_actions(
        self,
        interaction_step: int,
        prev_timestep: Dict[str, np.ndarray],
        training: bool,
    ) -> np.ndarray:
        if training:
            temperature = 1.0
        else:
            temperature = 0.0

        # current timestep observation is "next" observations from the previous timestep
        observations = jnp.asarray(prev_timestep["next_observation"])

        self._rng, actions = _sample_simbav2_actions(
            self._rng, self._actor, observations, temperature
        )
        actions = np.array(actions)

        return actions

    def update(self, update_step: int, batch: Dict[str, np.ndarray]) -> Dict:
        for key, value in batch.items():
            batch[key] = jnp.asarray(value)

        if self._cfg.ras:
            # random amplitude scaling: one scalar per batch, shared by obs and
            # next_obs so the transition stays self-consistent.
            self._rng, ras_key = jax.random.split(self._rng)
            z = jax.random.uniform(
                ras_key, (), minval=self._cfg.ras_a, maxval=self._cfg.ras_b
            )
            batch["observation"] = batch["observation"] * z
            batch["next_observation"] = batch["next_observation"] * z

        (
            self._rng,
            self._actor,
            self._critic,
            self._target_critic,
            self._temperature,
            update_info,
        ) = _update_simbav2_networks(
            rng=self._rng,
            actor=self._actor,
            critic=self._critic,
            target_critic=self._target_critic,
            temperature=self._temperature,
            batch=batch,
            gamma=self._cfg.gamma,
            n_step=self._cfg.n_step,
            critic_use_cdq=self._cfg.critic_use_cdq,
            critic_min_v=self._cfg.critic_min_v,
            critic_max_v=self._cfg.critic_max_v,
            critic_num_bins=self._cfg.critic_num_bins,
            critic_num_min=self._cfg.critic_num_min,
            target_tau=self._cfg.target_tau,
            temp_target_entropy=self._cfg.temp_target_entropy,
            actor_bc_alpha=self._cfg.actor_bc_alpha,
        )

        if (
            self._cfg.reset_interval > 0
            and update_step > 0
            and update_step % self._cfg.reset_interval == 0
        ):
            self._critic = _shrink_and_perturb(
                self._critic,
                self._init_critic_params,
                self._cfg.reset_alpha,
                self._reset_scaler_alpha,
            )
            if self._cfg.reset_actor:
                self._actor = _shrink_and_perturb(
                    self._actor,
                    self._init_actor_params,
                    self._cfg.reset_alpha,
                    self._reset_scaler_alpha,
                )

        # keys starting with "_" carry pytrees (e.g. gradients) meant for
        # get_metrics, not for the logger; stash them and return only scalars.
        self._last_update_aux = {
            k: v for k, v in update_info.items() if k.startswith("_")
        }
        update_info = {
            k: float(v)
            for k, v in update_info.items()
            if not k.startswith("_") and not isinstance(v, dict)
        }

        return update_info

    def get_metrics(self, batch: Dict[str, np.ndarray], update_info: Dict) -> Dict:
        """Plasticity diagnostics: dormant-neuron ratio, representation rank,
        feature norms, and parameter / gradient norms.

        Called every `metrics_per_interaction_step`; the rank computation runs an
        SVD per layer, so it is far too expensive to run every update.
        """
        for key, value in batch.items():
            batch[key] = jnp.asarray(value)

        self._rng, actor_activs, critic_activs = _collect_simbav2_activations(
            self._rng, self._actor, self._critic, batch
        )

        info = {}
        info.update(_plasticity_metrics(actor_activs, prefix="actor"))
        info.update(_plasticity_metrics(critic_activs, prefix="critic"))

        aux = getattr(self, "_last_update_aux", {})
        info.update(
            get_global_norms(
                self._actor.params, aux.get("_grads_actor"), prefix="actor"
            )
        )
        info.update(
            get_global_norms(
                self._critic.params, aux.get("_grads_critic"), prefix="critic"
            )
        )
        info.update(get_scaler_statistics(self._actor.params, prefix="actor"))
        info.update(get_scaler_statistics(self._critic.params, prefix="critic"))

        return {k: float(v) for k, v in info.items()}

    def save(self, path: str) -> None:
        self._actor.save(path + "/actor")
        self._critic.save(path + "/critic")
        self._target_critic.save(path + "/target_critic")
        self._temperature.save(path + "/temperature")

    def load(self, path: str) -> None:
        only_param = self._cfg.load_only_param
        param_key = self._cfg.load_param_key

        self._actor = self._actor.load(path + "/actor", param_key, only_param)
        self._critic = self._critic.load(path + "/critic", param_key, only_param)
        self._target_critic = self._target_critic.load(
            path + "/target_critic", param_key, only_param
        )
        self._temperature = self._temperature.load(
            path + "/temperature", None, only_param
        )

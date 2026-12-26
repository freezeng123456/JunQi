"""Typed configuration loading and validation for JunQi RL training."""

from __future__ import annotations

import argparse
import dataclasses
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, get_args, get_type_hints

import torch
import yaml

from junqi_rl.feature_specs import resolve_policy_features
from junqi_rl.networks.arrangement_net import ArrangementNetConfig
from junqi_rl.networks.belief_net import BeliefNetConfig
from junqi_rl.networks.junqi_net import JunqiNetConfig
from junqi_rl.training.arr_ppo import ArrangementPPOConfig
from junqi_rl.training.belief_ppo import BeliefPPOConfig
from junqi_rl.training.ppo import PPOConfig
from junqi_rl.training.opening_monitor import OpeningMonitorConfig


@dataclass
class EnvConfig:
    """Environment and rollout dimensions."""

    num_envs: int = 32
    steps_per_env: int = 128
    max_num_moves: int = 4000
    seed: int = 42
    use_gpu_rollout: bool = False
    show_mode: str = "DARK"


@dataclass
class ArrangementTrainConfig:
    """Optional arrangement-policy training."""

    enabled: bool = False
    independent_seat_resets: bool = False
    reset_reward_window: bool = False
    refresh_every: int = 1
    n_arr: int = 1024
    # Combined 4-seat boards uploaded to CUDA. 0 = zip n_arr//4 frozen
    # tuples (legacy). >0 independently re-pairs per-seat samples up to
    # this many rows so parallel games do not reuse a few hundred openings.
    pool_size: int = 10_000
    storage_duration: int = 4
    net: ArrangementNetConfig = field(default_factory=ArrangementNetConfig)
    ppo: ArrangementPPOConfig = field(default_factory=ArrangementPPOConfig)
    reg_temp_init: float = 0.1
    reg_temp_decay: float = 0.3
    reg_temp_floor: float = 0.0
    reg_norm: float = 10.0


@dataclass
class BeliefTrainConfig:
    """Belief-network training and inference (default on)."""

    enabled: bool = True
    refresh_every: int = 1
    buffer_capacity: int = 12_000
    warmup_rollouts: int = 20
    net: BeliefNetConfig | dict[str, Any] | None = None
    ppo: BeliefPPOConfig | dict[str, Any] | None = None
    infer_chunk_size: int = 128
    sample_every_steps: int = 0  # 0 preserves legacy terminal-only sampling
    sample_envs: int = 4
    neural_weight: float = 1.0
    neural_ramp_rollouts: int = 0
    max_kl_to_rules: float | None = None
    rule_only_input: bool = False
    min_train_updates: int = 0
    max_policy_kl_on_refresh: float = 0.0  # 0 disables the optional publication guard
    min_policy_entropy_ratio: float = .95


@dataclass
class RolloutTrainConfig:
    """GPU rollout storage strategy."""

    storage_mode: str = "full_obs"
    csr_legal_mask: bool = True
    csr_k_max: int = 256


@dataclass
class TrainConfig:
    """Complete training configuration."""

    reference_profile: str = ""
    distributed_world_size: int = 1
    export_milestone_weights: bool = False
    env: EnvConfig = field(default_factory=EnvConfig)
    net: JunqiNetConfig = field(default_factory=JunqiNetConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    arr: ArrangementTrainConfig = field(default_factory=ArrangementTrainConfig)
    belief: BeliefTrainConfig = field(default_factory=BeliefTrainConfig)
    rollout: RolloutTrainConfig = field(default_factory=RolloutTrainConfig)
    opening: OpeningMonitorConfig = field(default_factory=OpeningMonitorConfig)

    save_dir: str = "exps/default"
    total_rollouts: int = 10_000
    # Nonzero selects a cumulative completed-game budget within this lineage.
    # total_rollouts remains a safety ceiling, never a successful game target.
    target_completed_games: int = 0
    save_every_games: int = 500
    # Keep only the newest numbered checkpoints when nonzero. Symlink aliases
    # (latest/best) are not counted. Zero preserves historical unlimited save.
    checkpoint_keep: int = 0
    # Per-game JSON is useful for short diagnostics but grows without bound in
    # million-game runs. GameProgress summaries retain aggregate first-action
    # counts when this stream is disabled.
    write_training_games: bool = True
    # Record raw policy concentration at the first move of each real game.
    # Diagnostic only: no action replacement or extra model forward.
    track_first_policy: bool = False
    eval_every_games: int = 2000
    eval_enabled: bool = True
    save_every: int = 100
    eval_every: int = 50
    eval_num_games: int = 128
    eval_baseline_ckpt: str = ""
    eval_baseline_games: int = 0
    # GPU setup pools are process-global. Re-upload this fixed pool before
    # every primary evaluation so ArrangementNet refreshes cannot silently
    # change the test distribution from checkpoint to checkpoint.
    # Legacy flag name retained: now one uniform seeded lineup per game ID
    # across every batch, without uploading a process-global setup pool.
    eval_fixed_setup_pool: bool = True
    eval_setup_seed: int = 20_260_817
    # Keep game/reset seeds fixed across checkpoints so monitoring differences
    # are attributable to policy changes rather than a moving evaluation set.
    eval_game_seed: int = 20_260_817

    early_stop_win_rate: float = 0.0
    early_stop_patience: int = 3
    early_stop_min_rollout: int = 100

    resume: str = ""
    fork_reference_export: str = ""
    """Start a marginal branch from raw move/setup weights and the matching game journal."""
    init_policy: str = ""
    """Optional matching policy-only checkpoint; starts a fresh optimizer/run."""
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_wandb: bool = False
    wandb_project: str = "junqi-rl"
    wandb_run_name: str = ""
    log_every: int = 10
    seed: int = 42
    torch_deterministic: bool = False

    random_opponent: bool = True
    train_value_on_random_seats: bool = False
    reward_shaping: bool = True

    fixed_setup_styles: tuple[str, ...] | list[str] | None = None
    mixed_setup: bool = False
    mixed_own_team_styles: tuple[str, ...] | list[str] = ("T",)

    # Compatibility switches used by historical curriculum configs. New
    # experiments should disable the corresponding component instead.
    disable_arr_train: bool = False
    disable_belief_train: bool = False


def _nested_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` in place."""

    for key, value in override.items():
        if (
            key in base
            and isinstance(base[key], dict)
            and isinstance(value, dict)
        ):
            _nested_update(base[key], value)
        else:
            base[key] = value
    return base


def load_yaml_config(
    path: str | os.PathLike[str],
    *,
    _stack: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Load one YAML config and recursively resolve its optional parent.

    A child may declare ``extends: relative/or/absolute/path.yaml``. The
    parent is resolved relative to the child file, loaded first, and then
    recursively overridden by the child's remaining keys. Supporting one
    parent keeps the final precedence order unambiguous while avoiding copied
    production configs that drift apart.
    """

    config_path = os.path.realpath(os.fspath(path))
    if config_path in _stack:
        cycle = " -> ".join((*_stack, config_path))
        raise ValueError(f"configuration extends cycle: {cycle}")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"configuration file not found: {config_path}")

    with open(config_path, encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    if not isinstance(values, dict):
        raise ValueError(
            f"top-level YAML configuration must be a mapping: {config_path}"
        )

    parent = values.pop("extends", None)
    if parent is None:
        return values
    if not isinstance(parent, str) or not parent.strip():
        raise ValueError(
            f"configuration 'extends' must be a non-empty path: {config_path}"
        )

    parent_path = os.path.expanduser(parent)
    if not os.path.isabs(parent_path):
        parent_path = os.path.join(os.path.dirname(config_path), parent_path)
    resolved = load_yaml_config(
        parent_path,
        _stack=(*_stack, config_path),
    )
    return _nested_update(resolved, values)


def _dataclass_to_dict(obj: Any) -> Any:
    """Convert nested dataclasses to portable YAML values."""

    if dataclasses.is_dataclass(obj):
        return {
            item.name: _dataclass_to_dict(getattr(obj, item.name))
            for item in dataclasses.fields(obj)
        }
    if isinstance(obj, (list, tuple)):
        return [_dataclass_to_dict(value) for value in obj]
    return obj


def _nested_dataclass_type(annotation: Any) -> type[Any] | None:
    if isinstance(annotation, type) and dataclasses.is_dataclass(annotation):
        return annotation
    for candidate in get_args(annotation):
        if isinstance(candidate, type) and dataclasses.is_dataclass(candidate):
            return candidate
    return None


def _dict_to_dataclass(
    cls: type[Any],
    values: Any,
    *,
    path: str = "",
) -> Any:
    """Build a nested dataclass and reject misspelled configuration keys."""

    if not dataclasses.is_dataclass(cls) or not isinstance(values, dict):
        return values

    # Read historical YAML without reintroducing an averaging path. Keep
    # every other unknown-key error so typos cannot silently change a run.
    if cls in (ArrangementTrainConfig, BeliefTrainConfig, BeliefPPOConfig) and "ema_decay" in values:
        location = f"{path}.ema_decay" if path else f"{cls.__name__}.ema_decay"
        warnings.warn(
            f"{location} is ignored: parameter EMA has been removed; current parameters are used",
            UserWarning,
            stacklevel=2,
        )
        values = {name: value for name, value in values.items() if name != "ema_decay"}

    fields = {item.name: item for item in dataclasses.fields(cls)}
    unknown = sorted(set(values) - set(fields))
    if unknown:
        location = path or cls.__name__
        names = ", ".join(unknown)
        raise ValueError(f"unknown configuration key(s) at {location}: {names}")

    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, value in values.items():
        annotation = hints.get(name, fields[name].type)
        nested_cls = _nested_dataclass_type(annotation)
        child_path = f"{path}.{name}" if path else name
        if nested_cls is not None and isinstance(value, dict):
            kwargs[name] = _dict_to_dataclass(
                nested_cls,
                value,
                path=child_path,
            )
        else:
            kwargs[name] = value
    return cls(**kwargs)


def parse_overrides(items: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Parse ``section__field=value`` command-line overrides."""

    result: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(
                f"invalid override {item!r}; expected section__field=value"
            )
        key, value_text = item.split("=", 1)
        parts = [part.strip() for part in key.split("__")]
        if not parts or any(not part for part in parts):
            raise ValueError(f"invalid override key in {item!r}")
        try:
            value = yaml.safe_load(value_text)
        except yaml.YAMLError as exc:
            raise ValueError(f"invalid YAML value in override {item!r}") from exc

        target = result
        for part in parts[:-1]:
            existing = target.setdefault(part, {})
            if not isinstance(existing, dict):
                raise ValueError(f"override path collides at {part!r}")
            target = existing
        target[parts[-1]] = value
    return result


_FLAT_TO_ENV_KEYS = {"num_envs", "steps_per_env", "use_gpu_rollout"}
_NON_CONFIG_ARGS = {"config", "extra", "resume_cli", "validate_only"}


def validate_config(cfg: TrainConfig) -> None:
    """Fail before allocating models when a configuration is inconsistent."""
    cfg.opening.validate()
    if cfg.net.marginal_identity and cfg.reference_profile != 'ataraxos_marginal_distributed':
        raise ValueError("Marginal self-play must select the experimental distributed profile")
    if cfg.reference_profile:
        from .ataraxos_contract import validate_reference
        validate_reference(cfg)
    if cfg.ppo.timestep_order not in {"chronological", "shuffle"}:
        raise ValueError("invalid timestep order")
    for ppo in (cfg.ppo, cfg.arr.ppo):
        if ppo.train_chunk_size < 0 or not (ppo.ema_decay == 0 or 0 < ppo.ema_decay < 1):
            raise ValueError("invalid chunk size or EMA decay")
    if cfg.opening.enabled and not cfg.target_completed_games:
        raise ValueError("opening monitoring requires counted GPU training")
    if type(cfg.net.use_global_summary) is not bool:
        raise ValueError("net.use_global_summary must be a boolean")
    if cfg.fork_reference_export:
        if cfg.resume or cfg.init_policy:
            raise ValueError("fork_reference_export cannot be mixed with resume or init_policy")
        if cfg.reference_profile != "ataraxos_marginal_distributed" or not cfg.target_completed_games:
            raise ValueError("fork_reference_export requires counted distributed marginal training")
    if cfg.resume and cfg.init_policy:
        raise ValueError("resume and init_policy are mutually exclusive")
    if cfg.target_completed_games < 0 or cfg.checkpoint_keep < 0 or min(cfg.save_every_games, cfg.eval_every_games) <= 0:
        raise ValueError("game budget must be nonnegative and game cadences positive")
    if cfg.target_completed_games and (not cfg.env.use_gpu_rollout or
            cfg.net.identity_encoding != "known_only" or cfg.belief.enabled):
        raise ValueError("completed-game training requires GPU facts-only observations with legacy belief disabled")
    if cfg.target_completed_games and cfg.arr.enabled:
        if cfg.arr.storage_duration < (cfg.env.max_num_moves + cfg.env.steps_per_env - 1) // cfg.env.steps_per_env + cfg.arr.refresh_every:
            raise ValueError("arr.storage_duration must retain layouts until every in-flight game can finish")
        if cfg.fixed_setup_styles or cfg.mixed_setup:
            raise ValueError("learned arrangements cannot be combined with fixed or mixed setups")
    if cfg.track_first_policy and (not cfg.target_completed_games or
            not cfg.env.use_gpu_rollout or cfg.random_opponent or cfg.ppo.torch_compile):
        raise ValueError("track_first_policy requires completed-game GPU self-play and no compile")
    resolve_policy_features(cfg.net)
    from junqi_core.observation import validate_identity_encoding
    validate_identity_encoding(cfg.net.identity_encoding, cfg.net.use_global_summary)
    if cfg.net.identity_encoding == "known_only" and cfg.belief.enabled:
        raise ValueError("known_only uses staged belief training; legacy probability publication must be disabled")
    if cfg.env.show_mode != "DARK":
        raise ValueError("training and evaluation currently support env.show_mode=DARK only")

    positive = {
        "env.num_envs": cfg.env.num_envs,
        "env.steps_per_env": cfg.env.steps_per_env,
        "env.max_num_moves": cfg.env.max_num_moves,
        "total_rollouts": cfg.total_rollouts,
        "save_every": cfg.save_every,
        "eval_every": cfg.eval_every,
        "eval_num_games": cfg.eval_num_games,
        "log_every": cfg.log_every,
        "early_stop_patience": cfg.early_stop_patience,
        "arr.refresh_every": cfg.arr.refresh_every,
        "belief.refresh_every": cfg.belief.refresh_every,
        "belief.buffer_capacity": cfg.belief.buffer_capacity,
        "belief.infer_chunk_size": cfg.belief.infer_chunk_size,
        "belief.sample_envs": cfg.belief.sample_envs,
        "rollout.csr_k_max": cfg.rollout.csr_k_max,
        "ppo.value_minibatch_size": cfg.ppo.value_minibatch_size,
    }
    invalid = [name for name, value in positive.items() if value <= 0]
    if invalid:
        raise ValueError(
            "configuration values must be positive: " + ", ".join(invalid)
        )
    from .ataraxos_contract import setup_group_size
    if cfg.arr.n_arr <= 0 or (cfg.arr.n_arr * setup_group_size(cfg)) % 4:
        raise ValueError("arr.n_arr must be a positive multiple of 4 per setup bank")
    if cfg.arr.pool_size < 0:
        raise ValueError("arr.pool_size must be >= 0 (0 = zip-only pairing)")
    if min(cfg.belief.sample_every_steps, cfg.belief.neural_ramp_rollouts,
           cfg.belief.min_train_updates) < 0:
        raise ValueError("belief cadence, ramp, and minimum updates must be nonnegative")
    if not 0 <= cfg.belief.neural_weight <= 1:
        raise ValueError("belief.neural_weight must be in [0, 1]")
    if cfg.belief.max_kl_to_rules is not None and not 0 < cfg.belief.max_kl_to_rules < float('inf'):
        raise ValueError("belief.max_kl_to_rules must be finite and positive")
    if not 0 <= cfg.belief.max_policy_kl_on_refresh < float('inf'):
        raise ValueError("belief.max_policy_kl_on_refresh must be finite and nonnegative")
    if not 0 < cfg.belief.min_policy_entropy_ratio <= 1:
        raise ValueError("belief.min_policy_entropy_ratio must be in (0, 1]")
    if cfg.ppo.lr_schedule_unit not in {"grad_step", "rollout"}:
        raise ValueError(
            "ppo.lr_schedule_unit must be 'grad_step' or 'rollout'"
        )
    if cfg.ppo.temperature_schedule_unit not in {"grad_step", "rollout"}:
        raise ValueError(
            "ppo.temperature_schedule_unit must be 'grad_step' or 'rollout'"
        )
    if cfg.ppo.magnet_shape not in {"uniform_legal", "piece_then_dest"}:
        raise ValueError(
            "ppo.magnet_shape must be 'uniform_legal' or 'piece_then_dest'"
        )
    if cfg.ppo.adv_filter_scope not in {"timestep", "rollout"}:
        raise ValueError(
            "ppo.adv_filter_scope must be 'timestep' or 'rollout'"
        )
    if cfg.ppo.advantage_normalization not in {"standardize", "raw"}:
        raise ValueError("ppo.advantage_normalization must be 'standardize' or 'raw'")
    if cfg.ppo.return_perspective not in {"next_actor", "same_seat"}:
        raise ValueError("ppo.return_perspective must be 'next_actor' or 'same_seat'")
    if cfg.ppo.advantage_normalization == "raw" and not cfg.env.use_gpu_rollout:
        raise ValueError("raw advantages currently require the GPU rollout buffer")
    if cfg.ppo.return_perspective == "same_seat":
        if (not cfg.env.use_gpu_rollout or not cfg.target_completed_games or
                cfg.random_opponent or cfg.reward_shaping or cfg.ppo.gamma != 1.0 or
                cfg.ppo.minibatch_group != "timestep" or cfg.ppo.value_sample_scope != "policy" or
                cfg.ppo.torch_compile or cfg.eval_enabled):
            raise ValueError("same_seat requires counted GPU self-play, terminal-only rewards, "
                             "gamma=1, timestep policy batches, no compile and no interleaved evaluation")
    if cfg.ppo.value_sample_scope not in {"policy", "all_valid"}:
        raise ValueError(
            "ppo.value_sample_scope must be 'policy' or 'all_valid'"
        )
    if (
        cfg.ppo.value_sample_scope == "all_valid"
        and cfg.ppo.minibatch_group != "timestep"
    ):
        raise ValueError(
            "ppo.value_sample_scope='all_valid' requires "
            "ppo.minibatch_group='timestep'"
        )
    if cfg.ppo.minibatch_group not in {"global", "timestep"}:
        raise ValueError(
            "ppo.minibatch_group must be 'global' or 'timestep'"
        )
    cfg.ppo.get_dtype()
    if cfg.rollout.storage_mode not in {"full_obs", "compact_history"}:
        raise ValueError(
            "rollout.storage_mode must be 'full_obs' or 'compact_history'"
        )
    if cfg.rollout.storage_mode == "compact_history" and not cfg.env.use_gpu_rollout:
        raise ValueError(
            "compact_history requires env.use_gpu_rollout=true"
        )
    if cfg.mixed_setup and cfg.fixed_setup_styles:
        raise ValueError(
            "mixed_setup and fixed_setup_styles are mutually exclusive"
        )
    if cfg.mixed_setup and not cfg.mixed_own_team_styles:
        raise ValueError(
            "mixed_setup requires at least one mixed_own_team_styles entry"
        )


def load_config(args: argparse.Namespace) -> TrainConfig:
    """Resolve defaults, inherited YAML, CLI flags, then ``--set`` values."""

    resolved = _dataclass_to_dict(TrainConfig())
    config_path = getattr(args, "config", "")
    if config_path:
        path = os.fspath(config_path)
        yaml_values = load_yaml_config(path)
        _nested_update(resolved, yaml_values)
        print(f"[config] Loaded YAML: {path}")

    cli_values: dict[str, Any] = {}
    for key, value in vars(args).items():
        if key in _NON_CONFIG_ARGS or value is None:
            continue
        if "__" in key:
            target = cli_values
            parts = key.split("__")
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = value
        elif key in _FLAT_TO_ENV_KEYS:
            cli_values.setdefault("env", {})[key] = value
        else:
            cli_values[key] = value

    extra_values = parse_overrides(getattr(args, "extra", None) or [])
    _nested_update(cli_values, extra_values)
    _nested_update(resolved, cli_values)

    resume_cli = getattr(args, "resume_cli", "")
    if resume_cli:
        resolved["resume"] = resume_cli

    cfg = _dict_to_dataclass(TrainConfig, resolved)
    cfg.ppo.net = cfg.net
    validate_config(cfg)
    return cfg


__all__ = [
    "ArrangementTrainConfig",
    "BeliefTrainConfig",
    "EnvConfig",
    "RolloutTrainConfig",
    "TrainConfig",
    "_dataclass_to_dict",
    "_dict_to_dataclass",
    "_nested_update",
    "load_config",
    "load_yaml_config",
    "parse_overrides",
    "validate_config",
]

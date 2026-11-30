"""Train an SMPL motion tracker on AMASS with SuperMimic world-model acceleration."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, make_dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import mjlab
import tyro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import load_env_cfg
from supermimic.scripts.train_utils import create_env, setup_device

from smpl_mimic import config
from smpl_mimic.actors.base import BaseActorCfg
from smpl_mimic.actors.fsq_ae import BottleneckActorAECfg
from smpl_mimic.actors.registry import (
  actor_type_name,
  get_actor_cfg_cls,
  load_actor_plugin,
  registered_actors,
)
from smpl_mimic.engine.runner import SMPLTrackerRunner, SMPLTrackerRunnerCfg
from smpl_mimic.sim.smpl_env import MAXCOORD_TASK_ID, register_smpl_tasks


def _pre_extract_actor_opts(argv: list[str]) -> tuple[str | None, str | None]:
  """Pre-scan ``argv`` for ``--actor-plugin`` and ``--actor-type`` before ``tyro.cli``."""
  plugin: str | None = None
  actor_type: str | None = None
  for idx, token in enumerate(argv):
    if token == "--actor-plugin" and idx + 1 < len(argv):
      plugin = argv[idx + 1]
    elif token.startswith("--actor-plugin="):
      plugin = token.split("=", 1)[1]
    elif token == "--actor-type" and idx + 1 < len(argv):
      actor_type = argv[idx + 1]
    elif token.startswith("--actor-type="):
      actor_type = token.split("=", 1)[1]
  return plugin, actor_type


def _resolve_actor_cfg_cls(
  plugin_spec: str | None, actor_type: str | None
) -> type[BaseActorCfg]:
  before_keys = set(registered_actors())
  explicit_cls = load_actor_plugin(plugin_spec) if plugin_spec else None
  if actor_type is not None:
    return get_actor_cfg_cls(actor_type)
  if explicit_cls is not None:
    return explicit_cls
  new_keys = [k for k in registered_actors() if k not in before_keys]
  if len(new_keys) == 1:
    return get_actor_cfg_cls(new_keys[0])
  return BottleneckActorAECfg


def build_train_args_cls(
  plugin_spec: str | None = None, actor_type: str | None = None
) -> type:
  """Construct ``TrainArgs`` typed to the selected :class:`BaseActorCfg` subclass."""
  actor_cls = _resolve_actor_cfg_cls(plugin_spec, actor_type)
  resolved_name = actor_type or actor_type_name(actor_cls())

  @dataclass
  class _BaseTrainArgs:
    task: str = MAXCOORD_TASK_ID
    num_envs: int = 4096
    device: str | None = None
    motion_file: Path = config.AMASS_SMPL_DIR / "mjlab_train_11313"
    reset_perturbation_scale: float = 1.0
    actor_plugin: str | None = plugin_spec
    actor_type: str = resolved_name
    env: ManagerBasedRlEnvCfg = field(init=False)
    runner: SMPLTrackerRunnerCfg = field(default_factory=SMPLTrackerRunnerCfg)

    def __post_init__(self) -> None:
      register_smpl_tasks()
      self.env = load_env_cfg(self.task, play=False)

  return make_dataclass(
    "TrainArgs",
    [("actor", actor_cls, field(default_factory=actor_cls))],
    bases=(_BaseTrainArgs,),
  )


def parse_train_args(argv: list[str] | None = None) -> Any:
  raw_argv = list(sys.argv[1:] if argv is None else argv)
  plugin, actor_type = _pre_extract_actor_opts(raw_argv)
  register_smpl_tasks()
  args_cls = build_train_args_cls(plugin, actor_type)
  args = tyro.cli(args_cls, args=raw_argv, config=mjlab.TYRO_FLAGS)
  args.runner.actor = args.actor
  args.runner.actor_plugin = args.actor_plugin
  return args


def main(argv: list[str] | None = None) -> None:
  args = parse_train_args(argv)
  device = setup_device(args.device)
  motion_cfg = args.env.commands["motion"]
  motion_cfg.motion_file = str(args.motion_file)
  motion_cfg.sampling_mode = (
    "external" if args.runner.sampling_mode == "return" else args.runner.sampling_mode
  )
  if args.reset_perturbation_scale != 1.0:
    s = float(args.reset_perturbation_scale)
    motion_cfg.pose_range = {
      k: (lo * s, hi * s) for k, (lo, hi) in motion_cfg.pose_range.items()
    }
    motion_cfg.velocity_range = {
      k: (lo * s, hi * s) for k, (lo, hi) in motion_cfg.velocity_range.items()
    }
    j_lo, j_hi = motion_cfg.joint_position_range
    motion_cfg.joint_position_range = (j_lo * s, j_hi * s)
  env = create_env(args.env, args.num_envs, device)
  runner = SMPLTrackerRunner(env=env, cfg=args.runner, task_id=args.task, device=device)
  runner.run()


if __name__ == "__main__":
  main()

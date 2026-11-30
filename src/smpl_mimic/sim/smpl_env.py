"""SMPL tracking environment configurations and mjlab task registration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import mujoco_warp as mjwarp
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task
from mjlab.tasks.tracking import mdp as tracking_mdp
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.lab_api.math import matrix_from_quat
from supermimic.tasks.env_cfgs import (
  _goal_obs_group,
  _sensor_actor_group,
  body_ang_vel_w,
  body_lin_vel_w,
  body_pos_w,
  body_quat_w,
)

from smpl_mimic import config
from smpl_mimic.sim.smpl_robot import (
  SMPL_ACTION_SCALE,
  SMPL_BODY_NAMES,
  get_smpl_robot_cfg,
)
from smpl_mimic.wm.rewards import phc_track_term

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

TRACKING_TASK_ID = "SMPL-Tracking-Flat-v0"
MAXCOORD_TASK_ID = "SMPL-SuperMimic-MaxCoord-v0"
BASE_RL_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"


@dataclass(kw_only=True)
class QuietSimulationCfg(SimulationCfg):
  """SimulationCfg that silences expected per-world solver iteration overflow logs."""

  def apply_wp_opt(self, wp_opt: mjwarp.Option) -> None:
    super().apply_wp_opt(wp_opt)
    wp_opt.warn_overflow &= ~(
      int(mjwarp.OverflowType.ITERATIONS) | int(mjwarp.OverflowType.LS_ITERATIONS)
    )


def smpl_flat_tracking_env_cfg(
  play: bool = False,
  motion_file: str | None = None,
) -> ManagerBasedRlEnvCfg:
  """Flat-terrain tracking config for the 24-body / 69-DoF SMPL humanoid."""
  cfg = make_tracking_env_cfg()
  cfg.scene.entities = {"robot": get_smpl_robot_cfg()}

  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern="Pelvis", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="Pelvis", entity="robot"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = SMPL_ACTION_SCALE

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.anchor_body_name = "Pelvis"
  motion_cmd.body_names = SMPL_BODY_NAMES
  motion_cmd.motion_file = motion_file or str(config.AMASS_SMPL_DIR / "mjlab_train_11313")

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
    r".*_(Ankle|Toe)_collision$"
  )
  cfg.events["base_com"].params["asset_cfg"].body_names = ("Torso",)
  cfg.terminations["ee_body_pos"].params["body_names"] = (
    "L_Ankle",
    "R_Ankle",
    "L_Hand",
    "R_Hand",
  )
  cfg.viewer.body_name = "Pelvis"

  # 120 Hz physics, decimation 4 -> 30 Hz control matching AMASS packing.
  cfg.sim = QuietSimulationCfg(
    nconmax=256,
    njmax=512,
    mujoco=MujocoCfg(timestep=1.0 / 120.0, iterations=100, ls_iterations=50),
  )
  cfg.decimation = 4

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg


def smpl_phc_tracking_reward(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  """Compute [0, 1] world-frame tracking reward synced to WM kernel coefficients."""
  cmd = cast(MotionCommand, env.command_manager.get_term(command_name))
  coefs = getattr(env, "_smpl_reward_coefs", None) or {}
  return phc_track_term(
    pred_pos=cmd.robot_body_pos_w,
    pred_rot_mat=matrix_from_quat(cmd.robot_body_quat_w),
    pred_lin_vel=cmd.robot_body_lin_vel_w,
    pred_ang_vel=cmd.robot_body_ang_vel_w,
    target_pos=cmd.body_pos_w,
    target_quat=cmd.body_quat_w,
    target_lin_vel=cmd.body_lin_vel_w,
    target_ang_vel=cmd.body_ang_vel_w,
    **coefs,
  )


def smpl_maxcoord_env_cfg(
  play: bool = False,
  motion_file: str | None = None,
) -> ManagerBasedRlEnvCfg:
  """MaxCoord SuperMimic environment configuration on the SMPL humanoid."""
  cfg = smpl_flat_tracking_env_cfg(play=play, motion_file=motion_file)
  cfg.commands["motion"].anchor_body_name = "Pelvis"
  cfg.observations["actor"] = _sensor_actor_group()
  cfg.observations["goal"] = _goal_obs_group()
  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "body_pos_w": ObservationTermCfg(
        func=body_pos_w, params={"command_name": "motion"}
      ),
      "body_quat_w": ObservationTermCfg(
        func=body_quat_w, params={"command_name": "motion"}
      ),
      "body_lin_vel_w": ObservationTermCfg(
        func=body_lin_vel_w, params={"command_name": "motion"}
      ),
      "body_ang_vel_w": ObservationTermCfg(
        func=body_ang_vel_w, params={"command_name": "motion"}
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )
  cfg.events = {
    name: term
    for name, term in cfg.events.items()
    if name in {"foot_friction", "base_com", "encoder_bias"}
  }
  for key in (
    "motion_global_root_pos",
    "motion_global_root_ori",
    "motion_body_pos",
    "motion_body_ori",
    "motion_body_lin_vel",
    "motion_body_ang_vel",
    "self_collisions",
  ):
    cfg.rewards.pop(key, None)
  cfg.rewards["phc_tracking"] = RewardTermCfg(
    func=smpl_phc_tracking_reward,
    weight=1.0,
    params={"command_name": "motion"},
  )
  cfg.rewards["joint_limit"].weight = -2.0
  cfg.terminations.pop("ee_body_pos", None)
  cfg.terminations["anchor_pos_3d"] = TerminationTermCfg(
    func=tracking_mdp.bad_anchor_pos,
    params={"command_name": "motion", "threshold": 0.8},
  )
  return cfg


def register_smpl_tasks() -> None:
  """Idempotently register SMPL tasks into mjlab's task registry."""
  rl_cfg = load_rl_cfg(BASE_RL_TASK_ID)
  for task_id, factory in (
    (TRACKING_TASK_ID, smpl_flat_tracking_env_cfg),
    (MAXCOORD_TASK_ID, smpl_maxcoord_env_cfg),
  ):
    try:
      register_mjlab_task(
        task_id=task_id,
        env_cfg=factory(play=False),
        play_env_cfg=factory(play=True),
        rl_cfg=rl_cfg,
      )
    except ValueError:
      pass

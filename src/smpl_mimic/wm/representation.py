"""SMPL MaxCoord representation and motion task specification."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_inv, quat_mul
from supermimic.representations import MaxCoordRepresentation, actor_goal_dim
from supermimic.tasks.task_spec import TaskSpec
from supermimic.utils.helpers import quat_to_rot6d
from supermimic.utils.maxcoord_helpers import maxcoord_full_state_dim
from supermimic.utils.tracking_reward import tracking_reward

from smpl_mimic.wm.analytic_ik import SMPLAnalyticIK
from smpl_mimic.wm.rewards import phc_policy_reward

DEFAULT_FUTURE_STEPS: tuple[int, ...] = (0, 1, 2, 4, 7, 12, 18, 25)
BODY_3D_GOAL_FEATURES = 15  # rel_pos(3) + rel_rot6d(6) + rel_lin_vel(3) + rel_ang_vel(3)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.tracking.mdp.commands import MotionLoader
  from supermimic.sim_context import SimContext


def extract_action_scale_offset(env: object) -> tuple[torch.Tensor, torch.Tensor]:
  """Extract 1D ``(action_dim,)`` scale and offset tensors from an mjlab env."""
  action_manager = env.unwrapped.action_manager  # type: ignore[attr-defined]
  action_term = action_manager.get_term(action_manager.active_terms[0])
  device = env.unwrapped.device  # type: ignore[attr-defined]

  def _to_1d(val: float | int | torch.Tensor) -> torch.Tensor:
    if isinstance(val, (float, int)):
      return torch.full(
        (action_term.action_dim,), float(val), device=device, dtype=torch.float32
      )
    tensor = val.to(device).float()
    return tensor[0] if tensor.dim() > 1 else tensor

  return _to_1d(action_term.scale), _to_1d(action_term._offset)


class SMPLMaxCoordRepresentation(MaxCoordRepresentation):
  """MaxCoord representation wired with SMPLAnalyticIK, 3D goals, and PHC reward."""

  def __init__(
    self,
    num_bodies: int,
    default_joint_pos: torch.Tensor,
    *,
    include_rel_pos: bool = True,
    reward_mode: Literal["phc", "beyondmimic"] = "phc",
    action_rate_weight: float = 0.1,
    pos_sharp_coef: float = 100.0,
    pos_wide_coef: float = 10.0,
    pos_anchor_coef: float = 4.0,
    rot_sharp_coef: float = 10.0,
    rot_wide_coef: float = 1.0,
    pos_anchor_weight: float = 0.07,
    goal_mode: Literal["joint_window", "maxcoord_3d"] = "joint_window",
    future_steps: tuple[int, ...] = DEFAULT_FUTURE_STEPS,
  ) -> None:
    super().__init__(num_bodies, default_joint_pos)
    self.actor_goal_include_rel_pos = include_rel_pos
    self.policy_reward_mode: Literal["phc", "beyondmimic"] = reward_mode
    self.goal_mode: Literal["joint_window", "maxcoord_3d"] = goal_mode
    self.future_steps: tuple[int, ...] = tuple(int(s) for s in future_steps)
    self._joint_limit_weight: float = 2.0
    self._bound_env: ManagerBasedRlEnv | None = None

    device = default_joint_pos.device
    for name, val in (
      ("_action_rate_weight_buf", action_rate_weight),
      ("_pos_sharp_coef_buf", pos_sharp_coef),
      ("_pos_wide_coef_buf", pos_wide_coef),
      ("_pos_anchor_coef_buf", pos_anchor_coef),
      ("_rot_sharp_coef_buf", rot_sharp_coef),
      ("_rot_wide_coef_buf", rot_wide_coef),
      ("_pos_anchor_weight_buf", pos_anchor_weight),
    ):
      self.register_buffer(
        name,
        torch.tensor(float(val), device=device, dtype=torch.float32),
        persistent=False,
      )
    self.register_buffer(
      "_future_steps_buf",
      torch.tensor(self.future_steps, device=device, dtype=torch.long),
      persistent=False,
    )

  def set_reward_params(
    self,
    *,
    action_rate_weight: float | None = None,
    pos_sharp_coef: float | None = None,
    pos_wide_coef: float | None = None,
    pos_anchor_coef: float | None = None,
    rot_sharp_coef: float | None = None,
    rot_wide_coef: float | None = None,
    pos_anchor_weight: float | None = None,
  ) -> None:
    """Update reward coefficients in-place on 0-D device buffers (CUDA-graph safe)."""
    updates = (
      ("_action_rate_weight_buf", action_rate_weight),
      ("_pos_sharp_coef_buf", pos_sharp_coef),
      ("_pos_wide_coef_buf", pos_wide_coef),
      ("_pos_anchor_coef_buf", pos_anchor_coef),
      ("_rot_sharp_coef_buf", rot_sharp_coef),
      ("_rot_wide_coef_buf", rot_wide_coef),
      ("_pos_anchor_weight_buf", pos_anchor_weight),
    )
    for buf_name, val in updates:
      if val is not None:
        getattr(self, buf_name).fill_(float(val))
    if action_rate_weight is not None and self._bound_env is not None:
      rm = self._bound_env.reward_manager
      if "action_rate_l2" in rm._term_names:
        idx = rm._term_names.index("action_rate_l2")
        rm._term_cfgs[idx].weight = -float(action_rate_weight)

  def bind(self, env: ManagerBasedRlEnv, sim_context: SimContext) -> None:
    """Bind env buffers, precompute 3D goals if needed, and wire SMPLAnalyticIK."""
    self._bound_env = env
    env._smpl_reward_coefs = {  # type: ignore[attr-defined]
      "pos_sharp_coef": self._pos_sharp_coef_buf,
      "pos_wide_coef": self._pos_wide_coef_buf,
      "pos_anchor_coef": self._pos_anchor_coef_buf,
      "rot_sharp_coef": self._rot_sharp_coef_buf,
      "rot_wide_coef": self._rot_wide_coef_buf,
      "pos_anchor_weight": self._pos_anchor_weight_buf,
    }
    rm = env.reward_manager
    if "action_rate_l2" in rm._term_names:
      idx = rm._term_names.index("action_rate_l2")
      rm._term_cfgs[idx].weight = -float(self._action_rate_weight_buf.item())

    self._soft_joint_pos_limits = env.scene["robot"].data.soft_joint_pos_limits[0]
    term = env.cfg.rewards.get("joint_limit")
    self._joint_limit_weight = 0.0 if term is None else abs(float(term.weight))

    robot = env.scene["robot"]
    motion = env.command_manager.get_term("motion")
    device = self._default_joint_pos.device
    self.analytic_ik = SMPLAnalyticIK(
      env.sim.mj_model,
      robot.indexing.body_ids,
      robot.indexing.joint_q_adr,
      motion.body_indexes,
      device,
      self._default_joint_pos.dtype,
    )
    columns = sim_context.find("encoder_bias")
    self._encoder_bias = None if columns is None else (columns, sim_context)

    if self.goal_mode == "maxcoord_3d":
      loader = motion.motion
      total = int(loader.time_step_total)
      chunk = 65536
      pos_chunks, quat_chunks, vel_chunks, avel_chunks = [], [], [], []
      with torch.no_grad():
        for start in range(0, total, chunk):
          frames = torch.arange(
            start, min(start + chunk, total), device=device, dtype=torch.long
          )
          b_pos, b_quat, b_vel, b_avel = loader.body_state(frames)
          pos_chunks.append(b_pos.to(device=device, dtype=torch.float32))
          quat_chunks.append(b_quat.to(device=device, dtype=torch.float32))
          vel_chunks.append(b_vel.to(device=device, dtype=torch.float16))
          avel_chunks.append(b_avel.to(device=device, dtype=torch.float16))
      self.register_buffer("_ref_body_pos_w", torch.cat(pos_chunks, dim=0), persistent=False)
      self.register_buffer("_ref_body_quat_w", torch.cat(quat_chunks, dim=0), persistent=False)
      self.register_buffer("_ref_body_lin_vel_w", torch.cat(vel_chunks, dim=0), persistent=False)
      self.register_buffer("_ref_body_ang_vel_w", torch.cat(avel_chunks, dim=0), persistent=False)

  def resolved_wm_goal_dim(self, num_goals: int) -> int:
    if self.goal_mode == "maxcoord_3d":
      return len(self.future_steps) * self.num_bodies * BODY_3D_GOAL_FEATURES
    return num_goals

  def resolved_actor_goal_dim(self, num_goals: int) -> int:
    if self.goal_mode == "maxcoord_3d":
      return self.resolved_wm_goal_dim(num_goals)
    return num_goals if self.actor_goal_include_rel_pos else actor_goal_dim(num_goals)

  def actor_obs_dim(
    self, num_actions: int, num_goals: int, history_length: int
  ) -> int:
    sensor_or_state = (
      self.rep_state_dim
      if self.actor_obs_mode == "rep_state"
      else self.proprio_obs_dim(num_actions)
    )
    return history_length * sensor_or_state + self.resolved_actor_goal_dim(num_goals)

  def compute_wm_goal(
    self,
    motion: MotionLoader,
    motion_times: torch.Tensor,
    aux_state: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    if self.goal_mode != "maxcoord_3d":
      wm_goal, actor_goal = super().compute_wm_goal(motion, motion_times, aux_state)
      if self.actor_goal_include_rel_pos:
        return wm_goal, wm_goal
      return wm_goal, actor_goal

    clip = torch.searchsorted(motion.motion_ends, motion_times, right=True)
    clip = clip.clamp(max=motion.motion_ends.numel() - 1)
    last_valid = motion.motion_ends[clip] - 1
    idx = torch.minimum(
      motion_times[:, None] + self._future_steps_buf[None, :], last_valid[:, None]
    )

    tgt_pos = self._ref_body_pos_w[idx]  # (E, K, B, 3) float32
    tgt_quat = self._ref_body_quat_w[idx]  # (E, K, B, 4) float32
    tgt_vel = self._ref_body_lin_vel_w[idx].float()  # (E, K, B, 3)
    tgt_avel = self._ref_body_ang_vel_w[idx].float()  # (E, K, B, 3)

    num_envs, num_frames, num_bodies, _ = tgt_pos.shape
    root_pos = aux_state[:, :3][:, None, None, :]
    root_quat = aux_state[:, 3:7][:, None, None, :].expand(
      num_envs, num_frames, num_bodies, 4
    )
    rel_pos = quat_apply_inverse(root_quat, tgt_pos - root_pos)
    rel_quat = quat_mul(quat_inv(root_quat), tgt_quat)
    rel_rot6d = quat_to_rot6d(rel_quat)
    rel_vel = quat_apply_inverse(root_quat, tgt_vel)
    rel_avel = quat_apply_inverse(root_quat, tgt_avel)
    goal = torch.cat([rel_pos, rel_rot6d, rel_vel, rel_avel], dim=-1).reshape(
      num_envs, -1
    )
    return goal, goal

  def compute_wm_reward_from_reference(
    self,
    next_rep_state: torch.Tensor,
    next_aux_state: torch.Tensor,
    next_joint_state: torch.Tensor,
    action: torch.Tensor,
    last_action: torch.Tensor,
    target_body_pos_w: torch.Tensor,
    target_body_quat_w: torch.Tensor,
    target_body_lin_vel_w: torch.Tensor,
    target_body_ang_vel_w: torch.Tensor,
  ) -> torch.Tensor:
    pred_pos, pred_rot_mat, pred_lin_vel, pred_ang_vel = self.world_frame_bodies(
      next_aux_state, next_rep_state
    )
    if self.policy_reward_mode == "phc":
      return phc_policy_reward(
        pred_pos,
        pred_rot_mat,
        pred_lin_vel,
        pred_ang_vel,
        next_joint_state,
        action,
        last_action,
        target_body_pos_w,
        target_body_quat_w,
        target_body_lin_vel_w,
        target_body_ang_vel_w,
        self._soft_joint_pos_limits,
        self.dt,
        joint_limit_weight=self._joint_limit_weight,
        action_rate_weight=self._action_rate_weight_buf,
        pos_sharp_coef=self._pos_sharp_coef_buf,
        pos_wide_coef=self._pos_wide_coef_buf,
        pos_anchor_coef=self._pos_anchor_coef_buf,
        rot_sharp_coef=self._rot_sharp_coef_buf,
        rot_wide_coef=self._rot_wide_coef_buf,
        pos_anchor_weight=self._pos_anchor_weight_buf,
      )
    return tracking_reward(
      next_aux_state,
      pred_pos,
      pred_rot_mat,
      pred_lin_vel,
      pred_ang_vel,
      next_joint_state,
      action,
      last_action,
      target_body_pos_w,
      target_body_quat_w,
      target_body_lin_vel_w,
      target_body_ang_vel_w,
      self._soft_joint_pos_limits,
      self.dt,
    )


def create_smpl_representation(
  full_state_dim: int,
  num_actions: int,
  dt: float,
  decimation: int,
  default_joint_pos: torch.Tensor,
  actor_obs_mode: Literal["rep_state", "proprio"],
  *,
  include_rel_pos: bool = True,
  reward_mode: Literal["phc", "beyondmimic"] = "phc",
  action_rate_weight: float = 0.1,
  pos_sharp_coef: float = 100.0,
  pos_wide_coef: float = 10.0,
  pos_anchor_coef: float = 4.0,
  rot_sharp_coef: float = 10.0,
  rot_wide_coef: float = 1.0,
  pos_anchor_weight: float = 0.07,
  goal_mode: Literal["joint_window", "maxcoord_3d"] = "joint_window",
  future_steps: tuple[int, ...] = DEFAULT_FUTURE_STEPS,
) -> SMPLMaxCoordRepresentation:
  """Construct and configure :class:`SMPLMaxCoordRepresentation`."""
  if full_state_dim % 13 != 0:
    raise ValueError(
      f"MaxCoord full_state_dim ({full_state_dim}) must be divisible by 13"
    )
  num_bodies = full_state_dim // 13
  assert maxcoord_full_state_dim(num_bodies) == full_state_dim
  rep = SMPLMaxCoordRepresentation(
    num_bodies,
    default_joint_pos,
    include_rel_pos=include_rel_pos,
    reward_mode=reward_mode,
    action_rate_weight=action_rate_weight,
    pos_sharp_coef=pos_sharp_coef,
    pos_wide_coef=pos_wide_coef,
    pos_anchor_coef=pos_anchor_coef,
    rot_sharp_coef=rot_sharp_coef,
    rot_wide_coef=rot_wide_coef,
    pos_anchor_weight=pos_anchor_weight,
    goal_mode=goal_mode,
    future_steps=future_steps,
  )
  rep.actor_obs_mode = actor_obs_mode
  if actor_obs_mode == "proprio":
    rep.register_buffer(
      "_proprio_noise_bounds",
      rep.proprio_noise_bounds(num_actions, default_joint_pos.device),
      persistent=False,
    )
  rep.dt = dt
  rep.substep_coeff = (decimation + 1) / (2 * decimation)
  return rep


def make_smpl_motion_task(
  representation: SMPLMaxCoordRepresentation, num_goals: int
) -> TaskSpec:
  """Motion-tracking TaskSpec respecting ``representation.actor_goal_include_rel_pos``."""

  def extract(motion, motion_times, aux_state):
    _, actor_goal = representation.compute_wm_goal(motion, motion_times, aux_state)
    return actor_goal

  return TaskSpec(
    name="motion",
    goal_dim=representation.resolved_actor_goal_dim(num_goals),
    extract_training_goal=extract,
  )

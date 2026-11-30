"""Multi-scale world-frame PHC imitation reward for SMPL tracking."""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat
from supermimic.utils.helpers import rotation_error_magnitude

PHC_POS_WEIGHT = 0.5
PHC_ROT_WEIGHT = 0.3
PHC_VEL_WEIGHT = 0.1
PHC_ANG_WEIGHT = 0.1

PHC_POS_COEF = 100.0
PHC_ROT_COEF = 10.0
PHC_VEL_COEF = 0.1
PHC_ANG_COEF = 0.1

TRAIN_POS_COEF = PHC_POS_COEF / 10.0
ANCHOR_POS_COEF = 4.0
TRAIN_ROT_COEF = PHC_ROT_COEF / 10.0
PHC_TRACK_MAX = PHC_POS_WEIGHT + PHC_ROT_WEIGHT + PHC_VEL_WEIGHT + PHC_ANG_WEIGHT


def phc_track_term(
  pred_pos: torch.Tensor,
  pred_rot_mat: torch.Tensor,
  pred_lin_vel: torch.Tensor,
  pred_ang_vel: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  *,
  pos_sharp_coef: float | torch.Tensor = PHC_POS_COEF,
  pos_wide_coef: float | torch.Tensor = TRAIN_POS_COEF,
  pos_anchor_coef: float | torch.Tensor = ANCHOR_POS_COEF,
  rot_sharp_coef: float | torch.Tensor = PHC_ROT_COEF,
  rot_wide_coef: float | torch.Tensor = TRAIN_ROT_COEF,
  pos_anchor_weight: float | torch.Tensor = 0.07,
) -> torch.Tensor:
  """Unscaled [0, 1] three-scale position + two-scale rotation PHC tracking term."""
  pos_dist = (target_pos - pred_pos).square().sum(dim=-1).mean(dim=-1)
  tgt_mat = matrix_from_quat(target_quat)
  angle_dist = (rotation_error_magnitude(pred_rot_mat, tgt_mat) ** 2).mean(dim=-1)
  vel_dist = (target_lin_vel - pred_lin_vel).square().sum(dim=-1).mean(dim=-1)
  ang_dist = (target_ang_vel - pred_ang_vel).square().sum(dim=-1).mean(dim=-1)
  pos_mid_w = 0.25 - pos_anchor_weight
  return (
    0.25 * torch.exp(-pos_sharp_coef * pos_dist)
    + pos_mid_w * torch.exp(-pos_wide_coef * pos_dist)
    + pos_anchor_weight * torch.exp(-pos_anchor_coef * pos_dist)
    + 0.15 * torch.exp(-rot_sharp_coef * angle_dist)
    + 0.15 * torch.exp(-rot_wide_coef * angle_dist)
    + PHC_VEL_WEIGHT * torch.exp(-PHC_VEL_COEF * vel_dist)
    + PHC_ANG_WEIGHT * torch.exp(-PHC_ANG_COEF * ang_dist)
  )


def phc_policy_reward(
  pred_pos: torch.Tensor,
  pred_rot_mat: torch.Tensor,
  pred_lin_vel: torch.Tensor,
  pred_ang_vel: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  joint_limit_weight: float = 2.0,
  action_rate_weight: float | torch.Tensor = 0.1,
  pos_sharp_coef: float | torch.Tensor = PHC_POS_COEF,
  pos_wide_coef: float | torch.Tensor = TRAIN_POS_COEF,
  pos_anchor_coef: float | torch.Tensor = ANCHOR_POS_COEF,
  rot_sharp_coef: float | torch.Tensor = PHC_ROT_COEF,
  rot_wide_coef: float | torch.Tensor = TRAIN_ROT_COEF,
  pos_anchor_weight: float | torch.Tensor = 0.07,
) -> torch.Tensor:
  """World-frame four-term PHC kernel with multi-scale pos/rot and smoothness penalties."""
  track = phc_track_term(
    pred_pos=pred_pos,
    pred_rot_mat=pred_rot_mat,
    pred_lin_vel=pred_lin_vel,
    pred_ang_vel=pred_ang_vel,
    target_pos=target_pos,
    target_quat=target_quat,
    target_lin_vel=target_lin_vel,
    target_ang_vel=target_ang_vel,
    pos_sharp_coef=pos_sharp_coef,
    pos_wide_coef=pos_wide_coef,
    pos_anchor_coef=pos_anchor_coef,
    rot_sharp_coef=rot_sharp_coef,
    rot_wide_coef=rot_wide_coef,
    pos_anchor_weight=pos_anchor_weight,
  )
  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  penalty = action_rate_weight * action_rate
  if joint_limit_weight:
    joint_pos, _ = joint_state.chunk(2, dim=-1)
    lo, hi = soft_joint_pos_limits.unbind(-1)
    joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(
      dim=-1
    )
    penalty = penalty + joint_limit_weight * joint_limit
  return dt * (track - penalty)

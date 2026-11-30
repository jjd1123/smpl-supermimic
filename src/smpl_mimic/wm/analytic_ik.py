"""Multi-hinge analytic inverse kinematics supporting 3-hinge SMPL body chains."""

from __future__ import annotations

import math

import mujoco
import torch
from mjlab.utils.lab_api.math import matrix_from_quat
from supermimic.utils.analytic_ik import AnalyticIK

# Narrower-than-180 deg boxes so the Euler twin (u1+pi, pi-u2, u3+pi) cannot share
# the same box; keeps bent knees/hips on the continuous anatomical branch.
SMPL_DISAMBIG_DEG: dict[str, tuple[float, float]] = {
  "L_Hip_x": (-60.0, 60.0), "L_Hip_y": (-125.0, 40.0), "L_Hip_z": (-50.0, 50.0),
  "R_Hip_x": (-60.0, 60.0), "R_Hip_y": (-125.0, 40.0), "R_Hip_z": (-50.0, 50.0),
  "L_Knee_x": (-25.0, 25.0), "L_Knee_y": (-50.0, 145.0), "L_Knee_z": (-25.0, 25.0),
  "R_Knee_x": (-25.0, 25.0), "R_Knee_y": (-50.0, 145.0), "R_Knee_z": (-25.0, 25.0),
  "L_Ankle_x": (-35.0, 35.0), "L_Ankle_y": (-50.0, 40.0), "L_Ankle_z": (-30.0, 30.0),
  "R_Ankle_x": (-35.0, 35.0), "R_Ankle_y": (-50.0, 40.0), "R_Ankle_z": (-30.0, 30.0),
  "L_Toe_x": (-25.0, 25.0), "L_Toe_y": (-45.0, 70.0), "L_Toe_z": (-20.0, 20.0),
  "R_Toe_x": (-25.0, 25.0), "R_Toe_y": (-45.0, 70.0), "R_Toe_z": (-20.0, 20.0),
  "Torso_x": (-25.0, 25.0), "Torso_y": (-25.0, 70.0), "Torso_z": (-25.0, 25.0),
  "Spine_x": (-30.0, 30.0), "Spine_y": (-30.0, 30.0), "Spine_z": (-30.0, 30.0),
  "Chest_x": (-25.0, 25.0), "Chest_y": (-25.0, 25.0), "Chest_z": (-25.0, 25.0),
  "Neck_x": (-50.0, 50.0), "Neck_y": (-65.0, 65.0), "Neck_z": (-75.0, 75.0),
  "Head_x": (-45.0, 45.0), "Head_y": (-55.0, 55.0), "Head_z": (-65.0, 65.0),
  "L_Thorax_x": (-55.0, 55.0), "L_Thorax_y": (-55.0, 55.0), "L_Thorax_z": (-55.0, 55.0),
  "R_Thorax_x": (-55.0, 55.0), "R_Thorax_y": (-55.0, 55.0), "R_Thorax_z": (-55.0, 55.0),
  "L_Shoulder_x": (-89.0, 89.0), "L_Shoulder_y": (-89.0, 89.0), "L_Shoulder_z": (-89.0, 89.0),
  "R_Shoulder_x": (-89.0, 89.0), "R_Shoulder_y": (-89.0, 89.0), "R_Shoulder_z": (-89.0, 89.0),
  "L_Elbow_x": (-50.0, 50.0), "L_Elbow_y": (-50.0, 50.0), "L_Elbow_z": (-155.0, 10.0),
  "R_Elbow_x": (-50.0, 50.0), "R_Elbow_y": (-50.0, 50.0), "R_Elbow_z": (-10.0, 155.0),
  "L_Wrist_x": (-80.0, 80.0), "L_Wrist_y": (-75.0, 75.0), "L_Wrist_z": (-50.0, 50.0),
  "R_Wrist_x": (-80.0, 80.0), "R_Wrist_y": (-75.0, 75.0), "R_Wrist_z": (-50.0, 50.0),
  "L_Hand_x": (-20.0, 20.0), "L_Hand_y": (-20.0, 20.0), "L_Hand_z": (-20.0, 20.0),
  "R_Hand_x": (-20.0, 20.0), "R_Hand_y": (-20.0, 20.0), "R_Hand_z": (-20.0, 20.0),
}


def _reduce_multi_hinge(
  mj_model: mujoco.MjModel,
  body: int,
  row_of: dict[int, int],
  col_of: dict[int, int],
):
  """Reduce all hinges (2 or 3 per body) between ``body`` and its tracked ancestor."""
  path = [body]
  while (ancestor := int(mj_model.body_parentid[path[-1]])) not in row_of:
    path.append(ancestor)
  y = torch.eye(3, dtype=torch.float64)
  axes, joints = [], []
  for link in reversed(path):
    y = y @ matrix_from_quat(torch.from_numpy(mj_model.body_quat[link]).double())
    first = int(mj_model.body_jntadr[link])
    for joint in range(first, first + int(mj_model.body_jntnum[link])):
      axes.append(y @ torch.from_numpy(mj_model.jnt_axis[joint]).double())
      joints.append(joint)
  if len(joints) not in (2, 3):
    raise ValueError(
      f"Body {mj_model.body(body).name} has {len(joints)} hinges to its tracked "
      "parent; analytic IK requires 2 or 3."
    )
  x = torch.stack([axes[0], axes[1], torch.linalg.cross(axes[0], axes[1])])

  k = len(joints)
  qadr = [int(mj_model.jnt_qposadr[j]) for j in joints]
  sign, qpos0, lo, hi = torch.zeros(4, 3, dtype=torch.float64)
  sign[:k] = 1.0
  if k == 3:
    sign[2] = round(float(axes[2] @ x[2]))
  qpos0[:k] = torch.from_numpy(mj_model.qpos0[qadr])
  for idx, joint in enumerate(joints):
    name = mj_model.joint(joint).name
    if name in SMPL_DISAMBIG_DEG:
      d_lo, d_hi = SMPL_DISAMBIG_DEG[name]
      lo[idx], hi[idx] = math.radians(d_lo), math.radians(d_hi)
    else:
      lo[idx], hi[idx] = torch.from_numpy(mj_model.jnt_range[joint])
  cols = [col_of[adr] for adr in qadr] + [-1] * (3 - k)
  return row_of[ancestor], x.T, (x @ y).T, sign, qpos0, lo, hi, cols


class SMPLAnalyticIK(AnalyticIK):
  """AnalyticIK extended to chains where multiple XYZ hinges share one body."""

  def __init__(
    self,
    mj_model: mujoco.MjModel,
    body_ids: torch.Tensor,
    joint_q_adr: torch.Tensor,
    tracked_body_rows: torch.Tensor,
    device: torch.device | str,
    dtype: torch.dtype,
  ) -> None:
    tracked = [int(body_ids[row]) for row in tracked_body_rows]
    row_of = {body: row for row, body in enumerate(tracked)}
    col_of = {int(adr): col for col, adr in enumerate(joint_q_adr)}
    parent, a, b, sign, qpos0, lo, hi, cols = zip(
      *(_reduce_multi_hinge(mj_model, body, row_of, col_of) for body in tracked[1:]),
      strict=True,
    )
    self.parent = torch.tensor(parent, device=device)
    self.child = torch.arange(1, len(tracked), device=device)
    self.A, self.B, self.sign, self.qpos0, self.lo, self.hi = (
      torch.stack(t).to(device, dtype) for t in (a, b, sign, qpos0, lo, hi)
    )
    self.three = self.sign[:, 2] != 0
    slot_col = torch.tensor(cols).flatten()
    self.perm = slot_col.argsort()[slot_col.lt(0).sum() :].to(device)

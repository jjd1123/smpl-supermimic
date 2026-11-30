"""SMPL humanoid robot specification and mjlab/SuperMimic task registration."""

from smpl_mimic.sim.smpl_env import (
  MAXCOORD_TASK_ID,
  TRACKING_TASK_ID,
  register_smpl_tasks,
  smpl_flat_tracking_env_cfg,
  smpl_maxcoord_env_cfg,
)
from smpl_mimic.sim.smpl_robot import (
  FOOT_BODIES,
  NON_FOOT_INDICES,
  SMPL_ACTION_SCALE,
  SMPL_BODY_NAMES,
  SMPL_XML,
  get_smpl_robot_cfg,
  get_spec,
  smpl_joint_names,
)

__all__ = [
  "FOOT_BODIES",
  "MAXCOORD_TASK_ID",
  "NON_FOOT_INDICES",
  "SMPL_ACTION_SCALE",
  "SMPL_BODY_NAMES",
  "SMPL_XML",
  "TRACKING_TASK_ID",
  "get_smpl_robot_cfg",
  "get_spec",
  "register_smpl_tasks",
  "smpl_flat_tracking_env_cfg",
  "smpl_joint_names",
  "smpl_maxcoord_env_cfg",
]

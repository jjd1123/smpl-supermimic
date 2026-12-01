"""Self-contained 24-body / 69-DoF SMPL humanoid asset configuration."""

from __future__ import annotations

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from smpl_mimic import config

SMPL_XML = config.SMPL_MJCF_PATH

# MJCF body order (Pelvis first so MaxCoord treats it as the root).
SMPL_BODY_NAMES: tuple[str, ...] = (
  "Pelvis",
  "L_Hip",
  "L_Knee",
  "L_Ankle",
  "L_Toe",
  "R_Hip",
  "R_Knee",
  "R_Ankle",
  "R_Toe",
  "Torso",
  "Spine",
  "Chest",
  "Neck",
  "Head",
  "L_Thorax",
  "L_Shoulder",
  "L_Elbow",
  "L_Wrist",
  "L_Hand",
  "R_Thorax",
  "R_Shoulder",
  "R_Elbow",
  "R_Wrist",
  "R_Hand",
)

FOOT_BODIES: tuple[str, ...] = ("L_Ankle", "L_Toe", "R_Ankle", "R_Toe")
NON_FOOT_INDICES: tuple[int, ...] = (0, 1, 2, 5, 6, *range(9, 24))
EFFORT_LIMIT = 500.0
ARMATURE = 0.02

# (regex, stiffness, damping) for stable PD control on the SMPL humanoid.
PD_GROUPS: tuple[tuple[str, float, float], ...] = (
  (r".*_(Hip|Knee|Ankle)_.*", 800.0, 80.0),
  (r".*_Toe_.*", 500.0, 50.0),
  (r"(Torso|Spine|Chest)_.*", 1000.0, 100.0),
  (r"(Neck|Head|.*_Thorax|.*_Shoulder|.*_Elbow)_.*", 500.0, 50.0),
  (r".*_(Wrist|Hand)_.*", 300.0, 30.0),
)


def _exclude_adjacent_bodies(spec: mujoco.MjSpec) -> None:
  existing = {tuple(sorted((ex.bodyname1, ex.bodyname2))) for ex in spec.excludes}
  for body in spec.bodies:
    parent = body.parent
    if parent is None or parent.name in ("", "world"):
      continue
    pair = tuple(sorted((parent.name, body.name)))
    if pair in existing:
      continue
    spec.add_exclude(bodyname1=pair[0], bodyname2=pair[1])
    existing.add(pair)


def get_spec() -> mujoco.MjSpec:
  """Load built-in SMPL MJCF and configure actuators, IMU sensors, and contacts."""
  if not SMPL_XML.is_file():
    raise FileNotFoundError(f"Missing SMPL MJCF asset: {SMPL_XML}")
  spec = mujoco.MjSpec.from_file(str(SMPL_XML))

  for actuator in list(spec.actuators):
    spec.delete(actuator)

  pelvis = spec.body("Pelvis")
  if not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in pelvis.joints):
    pelvis.add_freejoint(name="Pelvis")
  if not any(s.name == "imu" for s in pelvis.sites):
    pelvis.add_site(name="imu", pos=[0.0, 0.0, 0.0], size=[0.01, 0.01, 0.01])

  existing_sensors = {s.name for s in spec.sensors}
  if "imu_ang_vel" not in existing_sensors:
    spec.add_sensor(
      name="imu_ang_vel",
      type=mujoco.mjtSensor.mjSENS_GYRO,
      objtype=mujoco.mjtObj.mjOBJ_SITE,
      objname="imu",
    )
  if "imu_lin_vel" not in existing_sensors:
    spec.add_sensor(
      name="imu_lin_vel",
      type=mujoco.mjtSensor.mjSENS_VELOCIMETER,
      objtype=mujoco.mjtObj.mjOBJ_SITE,
      objname="imu",
    )

  for joint in spec.joints:
    if joint.type == mujoco.mjtJoint.mjJNT_FREE:
      continue
    # Position actuators own stiffness/damping; clear XML springs to avoid doubling.
    joint.stiffness[:] = 0.0
    joint.damping[:] = 0.0
    joint.range[:] = (-180.0, 180.0)

  # Disable body-body self-collision while preserving ground contact, and align
  # contact margin/gap with ProtoMotions Newton/MuJoCo-Warp settings.
  for geom in spec.geoms:
    geom.conaffinity = 0
    geom.margin = 0.01
    geom.gap = 0.01
  _exclude_adjacent_bodies(spec)

  for body_name in FOOT_BODIES:
    for index, geom in enumerate(spec.body(body_name).geoms):
      geom.name = (
        f"{body_name}_collision" if index == 0 else f"{body_name}_collision_{index}"
      )

  return spec


def smpl_joint_names() -> list[str]:
  """Hinge names in MJCF order, matching MotionLoader's joint_names.json."""
  return [
    joint.name
    for joint in get_spec().joints
    if joint.type != mujoco.mjtJoint.mjJNT_FREE
  ]


# Put kd into viscous_damping so MuJoCo implicitfast retains damping when torque saturates.
SMPL_ARTICULATION = EntityArticulationInfoCfg(
  actuators=tuple(
    BuiltinPositionActuatorCfg(
      target_names_expr=(pattern,),
      stiffness=stiffness,
      damping=0.0,
      viscous_damping=damping,
      effort_limit=EFFORT_LIMIT,
      armature=ARMATURE,
    )
    for pattern, stiffness, damping in PD_GROUPS
  ),
  soft_joint_pos_limit_factor=0.9,
)

SMPL_ACTION_SCALE: dict[str, float] = {
  pattern: 0.25 * EFFORT_LIMIT / stiffness for pattern, stiffness, _ in PD_GROUPS
}


def get_smpl_robot_cfg() -> EntityCfg:
  """SMPL humanoid EntityCfg with actuators sorted by joint definition order."""
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.95)),
    spec_fn=get_spec,
    articulation=SMPL_ARTICULATION,
    sort_actuators=True,
  )

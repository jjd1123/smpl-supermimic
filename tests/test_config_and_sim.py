"""Tests for standalone repository layout, SMPL MJCF spec, rewards, optimizers, and curriculum."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import mjlab
import mujoco
import pytest
import supermimic
import torch

from smpl_mimic import config
from smpl_mimic.engine.curriculum import TrackerCurriculumCfg, TrackerCurriculumController
from smpl_mimic.engine.optim import CapturableMuon, ModelEMA, compute_cosine_lr
from smpl_mimic.sim.smpl_env import smpl_flat_tracking_env_cfg
from smpl_mimic.sim.smpl_robot import (
  FOOT_BODIES,
  SMPL_ARTICULATION,
  SMPL_BODY_NAMES,
  SMPL_XML,
  get_spec,
  smpl_joint_names,
)
from smpl_mimic.wm.rewards import PHC_TRACK_MAX, phc_policy_reward


def test_standalone_paths_and_editable_third_party() -> None:
  assert SMPL_XML.is_file()
  assert SMPL_XML.resolve().is_relative_to(config.PACKAGE_DIR)
  assert config.THIRD_PARTY_SUPERMIMIC.is_dir()
  assert config.THIRD_PARTY_MJLAB.is_dir()
  assert Path(supermimic.__file__).resolve().is_relative_to(
    config.THIRD_PARTY_SUPERMIMIC / "src"
  )
  assert Path(mjlab.__file__).resolve().is_relative_to(
    config.THIRD_PARTY_MJLAB / "src"
  )


def test_smpl_spec_structure() -> None:
  spec = get_spec()
  model = spec.compile()
  assert model.nbody == 25
  assert tuple(model.body(i).name for i in range(1, model.nbody)) == SMPL_BODY_NAMES
  assert model.njnt == 70
  assert model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
  assert (model.jnt_type[1:] == mujoco.mjtJoint.mjJNT_HINGE).all()
  assert model.nsensor == 2
  assert [model.sensor(i).name for i in range(model.nsensor)] == [
    "imu_ang_vel",
    "imu_lin_vel",
  ]
  for foot in FOOT_BODIES:
    assert any(
      g.name.startswith(f"{foot}_collision") for g in spec.body(foot).geoms
    )
  for geom in spec.geoms:
    assert geom.conaffinity == 0
    assert geom.margin == pytest.approx(0.01)
    assert geom.gap == pytest.approx(0.01)
  for act in SMPL_ARTICULATION.actuators:
    assert act.damping == 0.0
    assert act.viscous_damping is not None and act.viscous_damping > 0.0

  env_cfg = smpl_flat_tracking_env_cfg(play=False)
  assert env_cfg.sim.nconmax == 300
  assert env_cfg.sim.njmax == 512
  assert env_cfg.sim.mujoco.impratio == pytest.approx(10.0)
  assert env_cfg.sim.mujoco.ccd_iterations == 500
  assert env_cfg.sim.mujoco.integrator == "implicitfast"
  assert env_cfg.sim.mujoco.solver == "newton"
  assert env_cfg.sim.mujoco.cone == "pyramidal"

  joint_names_file = config.AMASS_SMPL_DIR / "mjlab_test" / "joint_names.json"
  if joint_names_file.is_file():
    expected_joints = json.loads(joint_names_file.read_text())
    assert smpl_joint_names() == expected_joints


def test_phc_policy_reward() -> None:
  b, nbody, njnt = 4, 24, 69
  dt = 1.0 / 30.0
  pos = torch.randn(b, nbody, 3)
  rot = torch.eye(3).expand(b, nbody, 3, 3).contiguous()
  quat = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(b, nbody, 4).contiguous()
  vel = torch.zeros(b, nbody, 3)
  ang = torch.zeros(b, nbody, 3)
  jstate = torch.zeros(b, 2 * njnt)
  act = torch.zeros(b, njnt)
  limits = torch.tensor([-3.14, 3.14]).expand(njnt, 2)

  r_exact = phc_policy_reward(
    pos, rot, vel, ang, jstate, act, act, pos, quat, vel, ang, limits, dt
  )
  assert torch.allclose(r_exact, torch.full((b,), PHC_TRACK_MAX * dt), atol=1e-5)

  shifted = pos.clone()
  shifted[:, 1, 0] += 0.5
  r_shift = phc_policy_reward(
    shifted, rot, vel, ang, jstate, act, act, pos, quat, vel, ang, limits, dt
  )
  assert (r_shift < r_exact).all()


def test_capturable_muon_and_ema() -> None:
  layer = torch.nn.Linear(16, 16, bias=False)
  lr_t = torch.tensor(1e-2, dtype=torch.float32)
  opt = CapturableMuon([layer.weight], lr=lr_t, weight_decay=0.0, momentum=0.9)

  x = torch.randn(4, 16)
  opt.zero_grad()
  layer(x).square().mean().backward()
  w_before = layer.weight.detach().clone()
  opt.step(keep=torch.tensor(True))
  assert not torch.equal(layer.weight.detach(), w_before)

  w_snap = layer.weight.detach().clone()
  buf_snap = opt.state[layer.weight]["momentum_buffer"].detach().clone()
  opt.zero_grad()
  (layer(x) * 1e4).square().mean().backward()
  opt.step(keep=torch.tensor(False))
  assert torch.equal(layer.weight.detach(), w_snap)
  assert torch.equal(opt.state[layer.weight]["momentum_buffer"].detach(), buf_snap)

  lr_t.fill_(0.0)
  opt.zero_grad()
  layer(x).square().mean().backward()
  opt.step(keep=torch.tensor(True))
  assert torch.equal(layer.weight.detach(), w_snap)

  net = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.BatchNorm1d(8))
  net.train()
  ema = ModelEMA(net, decay=0.9)
  _ = net(torch.randn(4, 8))
  with torch.no_grad():
    net[0].weight.add_(2.0)
  ema.update(net)
  assert torch.allclose(ema.module[1].running_mean, net[1].running_mean)
  assert not torch.allclose(ema.module[0].weight, net[0].weight)


def test_cosine_lr_and_curriculum() -> None:
  base = 2e-4
  assert compute_cosine_lr(0, 1000, base) == pytest.approx(base)
  assert compute_cosine_lr(300, 1000, base) == pytest.approx(base)
  assert compute_cosine_lr(999, 1000, base, min_ratio=0.25, decay_start_frac=0.3) == pytest.approx(
    base * 0.25, rel=1e-4
  )

  cfg = TrackerCurriculumCfg(enabled=True)
  ctrl = TrackerCurriculumController(cfg, max_iterations=100000)
  for s in range(0, 25000, 1000):
    st = ctrl.observe(s, wm_loss=0.0095, ep_len=95.0, uniform_ret=0.35)
  assert st.progress == pytest.approx(0.0)

  for s in range(25000, 56000, 500):
    st = ctrl.observe(s, wm_loss=0.0068, ep_len=145.0, uniform_ret=0.45)
  assert 0.0 < st.progress <= cfg.gate_b_cap + 1e-6

  prog_before = st.progress
  st_spk = ctrl.observe(56500, wm_loss=0.0068, ep_len=145.0, uniform_ret=0.52, spike_skipped=1.0)
  assert st_spk.frozen and st_spk.progress == pytest.approx(prog_before)

  for s in range(57000, 100000, 100):
    st_end = ctrl.observe(s, wm_loss=0.0038, ep_len=175.0, uniform_ret=0.72, spike_skipped=0.0)
  assert st_end.progress == pytest.approx(1.0)
  assert st_end.pos_sharp_coef == pytest.approx(cfg.pos_sharp_final)


def test_isolated_subpackage_imports() -> None:
  for mod in ("smpl_mimic.sim.smpl_robot", "smpl_mimic.wm"):
    subprocess.run(
      [sys.executable, "-c", f"import {mod}"],
      check=True,
    )

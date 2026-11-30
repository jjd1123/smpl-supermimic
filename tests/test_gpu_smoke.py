"""End-to-end GPU smoke tests for built-in FSQ actor and custom external plugin actor."""

from __future__ import annotations

import json
import os

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg
from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
from supermimic.learners.wm_learner import WorldModelLearnerCfg
from supermimic.scripts.train_utils import create_env

from smpl_mimic import config
from smpl_mimic.actors import BottleneckActorAECfg, load_actor_plugin
from smpl_mimic.engine.curriculum import TrackerCurriculumCfg
from smpl_mimic.engine.policy_learner import SMPLActorCriticPolicyLearner
from smpl_mimic.engine.runner import SMPLTrackerRunner, SMPLTrackerRunnerCfg
from smpl_mimic.eval.amass_eval import build_eval_env, evaluate_checkpoint
from smpl_mimic.sim.smpl_env import MAXCOORD_TASK_ID, register_smpl_tasks
from smpl_mimic.wm.wm_learner import SMPLWorldModelLearner


@pytest.mark.skipif(
  not torch.cuda.is_available() or not (config.AMASS_SMPL_DIR / "mjlab_test").is_dir(),
  reason="CUDA and AMASS test pack required for GPU smoke tests",
)
def test_builtin_fsq_gpu_smoke() -> None:
  os.environ.setdefault("MUJOCO_GL", "egl")
  register_smpl_tasks()
  env_cfg = load_env_cfg(MAXCOORD_TASK_ID, play=False)
  branch_dir = config.AMASS_SMPL_DIR / "mjlab_test_branch"
  motion_dir = branch_dir if branch_dir.is_dir() else (config.AMASS_SMPL_DIR / "mjlab_test")
  env_cfg.commands["motion"].motion_file = str(motion_dir)
  env_cfg.commands["motion"].sampling_mode = "external"

  env = create_env(env_cfg, num_envs=8, device="cuda:0")
  try:
    cfg = SMPLTrackerRunnerCfg(
      run_name="smoke-fsq",
      buffer_size=32,
      actor=BottleneckActorAECfg(
        bottleneck="fsq",
        latent_dim=40,
        num_fsq_levels=9,
        hidden_dims=(128, 128),
      ),
      critic_hidden_dims=(128, 64),
      dynamics_hidden_dims=(256, 256),
      wm=WorldModelLearnerCfg(num_batches=1, batch_size=8, horizon=4),
      policy=ActorCriticPolicyLearnerCfg(num_batches=1, batch_size=8, horizon=4),
    )
    runner = SMPLTrackerRunner(env=env, cfg=cfg, task_id=MAXCOORD_TASK_ID, device="cuda:0")
    runner.env.reset()
    runner._seed_sim_history()

    # Check SMPLAnalyticIK round-trip rotation equivalence.
    obs = runner.env.get_observations()
    rep_state = runner._representation.represent(obs["full_state"].to("cuda:0"))
    jstate_ik = runner._representation.joint_state(rep_state)
    q_ik, _ = jstate_ik.chunk(2, dim=-1)
    q_sim = runner.env.unwrapped.scene["robot"].data.joint_pos
    from mjlab.utils.lab_api.math import matrix_from_quat, quat_from_euler_xyz

    def _chain_rot(q: torch.Tensor) -> torch.Tensor:
      xyz = q.reshape(-1, 23, 3)
      return matrix_from_quat(quat_from_euler_xyz(xyz[..., 0], xyz[..., 1], xyz[..., 2]))

    assert float((_chain_rot(q_ik) - _chain_rot(q_sim)).abs().max()) < 1e-4

    for _ in range(8):
      runner.step()

    assert isinstance(runner.world_model_learner, SMPLWorldModelLearner)
    assert isinstance(runner.policy_learner, SMPLActorCriticPolicyLearner)
    for _ in range(4):
      wm_logs = runner.world_model_learner.update(
        runner.replay_buffer.sample(cfg.wm.horizon, cfg.wm.batch_size)
        for _ in range(cfg.wm.num_batches)
      )
      policy_logs = runner.policy_learner.update()
    assert all(torch.isfinite(v).all() for v in wm_logs.values())
    assert all(torch.isfinite(v).all() for v in policy_logs.values())

    # In-place LR and reward updates after CUDA-graph capture must replay cleanly.
    runner.world_model_learner.set_lr(5e-5)
    runner.policy_learner.set_lr(5e-5, 8e-5)
    runner._representation.set_reward_params(pos_sharp_coef=320.0, pos_anchor_weight=0.0)
    policy_logs2 = runner.policy_learner.update()
    assert all(torch.isfinite(v).all() for v in policy_logs2.values())
    assert float(policy_logs2["Policy/lr"]) == pytest.approx(5e-5)
  finally:
    env.close()


@pytest.mark.skipif(
  not torch.cuda.is_available() or not (config.AMASS_SMPL_DIR / "mjlab_test").is_dir(),
  reason="CUDA and AMASS test pack required for GPU smoke tests",
)
def test_custom_actor_plugin_train_and_eval_gpu_smoke(tmp_path, monkeypatch) -> None:
  os.environ.setdefault("MUJOCO_GL", "egl")
  monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)

  plugin_path = str(config.ROOT / "scripts" / "custom_actor_example.py")
  custom_cfg_cls = load_actor_plugin(f"{plugin_path}:CustomResidualActorCfg")
  assert custom_cfg_cls is not None

  register_smpl_tasks()
  env_cfg = load_env_cfg(MAXCOORD_TASK_ID, play=False)
  env_cfg.commands["motion"].motion_file = str(config.AMASS_SMPL_DIR / "mjlab_test")
  env_cfg.commands["motion"].sampling_mode = "external"

  env = create_env(env_cfg, num_envs=8, device="cuda:0")
  try:
    cfg = SMPLTrackerRunnerCfg(
      run_name="smoke-custom-actor",
      buffer_size=32,
      goal_mode="maxcoord_3d",
      actor=custom_cfg_cls(hidden_dim=128, num_blocks=2),
      actor_plugin=plugin_path,
      critic_hidden_dims=(128, 64),
      dynamics_hidden_dims=(256, 256),
      wm=WorldModelLearnerCfg(num_batches=1, batch_size=8, horizon=4),
      policy=ActorCriticPolicyLearnerCfg(num_batches=1, batch_size=8, horizon=4),
      curriculum=TrackerCurriculumCfg(enabled=True),
    )
    runner = SMPLTrackerRunner(env=env, cfg=cfg, task_id=MAXCOORD_TASK_ID, device="cuda:0")
    log_dir = runner._create_log_dir()
    runner.env.reset()
    runner._seed_sim_history()
    for _ in range(8):
      runner.step()
    for _ in range(4):
      wm_logs = runner.world_model_learner.update(
        runner.replay_buffer.sample(cfg.wm.horizon, cfg.wm.batch_size)
        for _ in range(cfg.wm.num_batches)
      )
      policy_logs = runner.policy_learner.update()
    assert all(torch.isfinite(v).all() for v in wm_logs.values())
    assert all(torch.isfinite(v).all() for v in policy_logs.values())

    ckpt_path = log_dir / "actor.pt"
    torch.save(runner.policy_learner.actor.state_dict(), ckpt_path)
    meta = json.loads((log_dir / "meta.json").read_text())
    assert meta["actor_type"] == "custom_res_mlp"
    assert meta["actor_plugin"] == plugin_path
  finally:
    env.close()

  # Verify evaluation reconstructs the custom actor from meta.json automatically.
  eval_env = build_eval_env(device="cuda:0", num_envs=4)
  try:
    res = evaluate_checkpoint(ckpt_path, "custom_smoke", eval_env, "cuda:0", max_clips=4)
    assert res["actor_type"] == "custom_res_mlp"
    assert res["goal_mode"] == "maxcoord_3d"
    assert res["num_clips"] == 4
  finally:
    eval_env.close()

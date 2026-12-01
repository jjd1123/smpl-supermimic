"""Closed-loop AMASS 138-clip evaluation (PHC 0.5m protocol) for any BaseTrackerActor."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from supermimic.tasks.task_spec import build_actor_obs_td

from smpl_mimic import config
from smpl_mimic.actors.base import BaseTrackerActor
from smpl_mimic.actors.fsq_ae import BottleneckActorAECfg
from smpl_mimic.actors.registry import (
  actor_cfg_from_dict,
  actor_type_name,
  load_actor_plugin,
)
from smpl_mimic.engine.runner import (
  SMPLTrackerRunnerCfg,
  build_smpl_actor,
  build_smpl_world_model,
)
from smpl_mimic.sim.smpl_env import MAXCOORD_TASK_ID, register_smpl_tasks
from smpl_mimic.sim.smpl_robot import NON_FOOT_INDICES

TERM_THRESHOLD = 0.5


@dataclass
class Eval138Cfg:
  motion_dir: Path = config.AMASS_SMPL_DIR / "mjlab_test"
  num_envs: int = 46


def build_eval_env(
  device: str, num_envs: int, motion_dir: Path | None = None
) -> RslRlVecEnvWrapper:
  register_smpl_tasks()
  env_cfg = load_env_cfg(MAXCOORD_TASK_ID, play=True)
  env_cfg.scene.num_envs = num_envs
  env_cfg.seed = 0
  env_cfg.episode_length_s = int(1e9)
  env_cfg.observations["actor"].enable_corruption = False
  env_cfg.events.pop("push_robot", None)
  env_cfg.terminations.clear()

  motion_cfg = env_cfg.commands["motion"]
  assert isinstance(motion_cfg, MotionCommandCfg)
  motion_cfg.motion_file = str(motion_dir or (config.AMASS_SMPL_DIR / "mjlab_test"))
  motion_cfg.sampling_mode = "start"
  motion_cfg.pose_range = {}
  motion_cfg.velocity_range = {}
  motion_cfg.joint_position_range = (0.0, 0.0)
  return RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))


def _infer_runner_cfg(
  ckpt: Path,
  state: dict[str, torch.Tensor],
  num_goals: int,
  rep_state_dim: int,
  *,
  actor_plugin: str | None = None,
) -> SMPLTrackerRunnerCfg:
  """Reconstruct runner + actor config from ``meta.json`` (or legacy state shapes)."""
  if actor_plugin:
    load_actor_plugin(actor_plugin)

  meta_path = ckpt.parent / "meta.json"
  if meta_path.is_file():
    meta: dict[str, Any] = json.loads(meta_path.read_text())
    saved_plugin = actor_plugin or meta.get("actor_plugin")
    if saved_plugin:
      load_actor_plugin(saved_plugin)

    if "actor_type" in meta and isinstance(meta.get("actor_cfg"), dict):
      actor_cfg = actor_cfg_from_dict(meta["actor_type"], meta["actor_cfg"])
    else:
      # Compatibility with older flat meta.json checkpoints.
      actor_cfg = BottleneckActorAECfg(
        bottleneck=meta.get("bottleneck", "tanh"),
        latent_dim=int(meta.get("latent_dim", 32)),
        num_fsq_levels=int(meta.get("num_fsq_levels", 9)),
        hidden_dims=tuple(meta.get("actor_hidden_dims", (2048, 1024, 512, 256))),
        slot_mix=meta.get("slot_mix", {"motion": 1.0}),
      )

    return SMPLTrackerRunnerCfg(
      representation="maxcoord",
      actor_obs=meta.get("actor_obs", "rep_state"),
      history_length=int(meta.get("history_length", 1)),
      actor=actor_cfg,
      actor_plugin=saved_plugin,
      include_rel_pos=bool(meta.get("include_rel_pos", True)),
      reward_mode=meta.get("reward_mode", "phc"),
      goal_mode=meta.get("goal_mode", "joint_window"),
      future_steps=tuple(meta.get("future_steps", (0, 1, 2, 4, 7, 12, 18, 25))),
    )

  # Fallback for legacy checkpoints without meta.json.
  obs_mean = state.get("obs_normalizer._mean")
  actor_obs = (
    "rep_state"
    if obs_mean is not None and int(obs_mean.shape[-1]) == rep_state_dim
    else "proprio"
  )
  mean_key = "goal_normalizers.motion._mean"
  include_rel_pos = (
    int(state[mean_key].shape[-1]) == num_goals if mean_key in state else True
  )
  enc_weights = [
    (int(k.split(".")[2]), v)
    for k, v in state.items()
    if k.startswith("encoders.motion.") and k.endswith(".weight")
  ]
  latent_dim = (
    int(max(enc_weights, key=lambda kv: kv[0])[1].shape[0]) if enc_weights else 32
  )
  return SMPLTrackerRunnerCfg(
    representation="maxcoord",
    actor_obs=actor_obs,
    actor=BottleneckActorAECfg(bottleneck="tanh", latent_dim=latent_dim),
    include_rel_pos=include_rel_pos,
  )


def load_actor_for_eval(
  ckpt: Path,
  env: RslRlVecEnvWrapper,
  device: str,
  *,
  actor_plugin: str | None = None,
):
  state = torch.load(ckpt, map_location=device, weights_only=True)
  base_cfg = SMPLTrackerRunnerCfg()
  probe_wm = build_smpl_world_model(base_cfg, env, device)
  cfg = _infer_runner_cfg(
    ckpt,
    state,
    probe_wm.num_goals,
    probe_wm.representation.rep_state_dim,
    actor_plugin=actor_plugin,
  )
  wm = build_smpl_world_model(cfg, env, device)
  actor = build_smpl_actor(cfg, wm, device)
  encoders = getattr(actor, "encoders", None)
  if encoders is not None and "velocity" not in encoders:
    state = {
      k: v
      for k, v in state.items()
      if not k.startswith(("encoders.velocity.", "goal_normalizers.velocity."))
    }
  actor.load_state_dict(state, strict=True)
  actor.eval()
  return cfg, wm, actor


def _place_batch(motion, env: RslRlVecEnvWrapper, frames: list[int]) -> None:
  base = env.unwrapped
  device = base.device
  frames_t = torch.tensor(frames, device=device, dtype=torch.long)
  env_ids = torch.arange(len(frames), device=device, dtype=torch.long)
  motion.set_time_steps(env_ids, frames_t)
  origins = base.scene.env_origins[env_ids]
  motion._write_reference_state_to_sim(
    env_ids,
    motion.motion.root_pos_w[frames_t] + origins,
    motion.motion.root_quat_w[frames_t],
    motion.motion.root_lin_vel_w[frames_t],
    motion.motion.root_ang_vel_w[frames_t],
    motion.joint_pos[env_ids],
    motion.joint_vel[env_ids],
  )
  base.scene.write_data_to_sim()
  base.sim.forward()
  base.sim.sense()
  motion.update_relative_body_poses()
  base.observation_manager.compute(update_history=True)


def _build_eval_actor_td(
  env: RslRlVecEnvWrapper,
  wm,
  actor: BaseTrackerActor,
  history_buf: torch.Tensor | None,
) -> tuple[Any, torch.Tensor | None]:
  base = env.unwrapped
  obs = env.get_observations()
  states = obs["full_state"].to(base.device)
  motion = base.command_manager.get_term("motion")
  times = motion.time_steps.to(base.device).clone()
  rep = wm.representation.represent(states)
  aux = wm.representation.extract_aux_state(states)
  ctx = wm.sim_context.read(base)
  sensor = wm.representation.compute_actor_sensor(
    rep, ctx, sim_actor_obs=obs["actor"].to(base.device), aux_state=aux
  )
  if history_buf is None:
    history = sensor.unsqueeze(1)
  else:
    history_buf = torch.cat([history_buf[:, 1:], sensor.unsqueeze(1)], dim=1)
    history = history_buf
  goals = {
    spec.name: spec.extract_training_goal(motion.motion, times, aux)
    for spec in actor.task_specs
  }
  return build_actor_obs_td(goals, history), history_buf


def evaluate_checkpoint(
  ckpt: Path,
  label: str,
  env: RslRlVecEnvWrapper,
  device: str,
  *,
  max_clips: int | None = None,
  actor_plugin: str | None = None,
) -> dict:
  """Evaluate one checkpoint on all (or ``max_clips`` strided) clips under PHC 0.5m."""
  base = env.unwrapped
  cfg, wm, actor = load_actor_for_eval(
    ckpt, env, device, actor_plugin=actor_plugin
  )
  motion = base.command_manager.get_term("motion")
  ends = motion.motion.motion_ends.detach().cpu().numpy()
  starts = np.concatenate([[0], ends[:-1]])
  lengths = ends - starts
  names = list(motion.motion.motion_names)
  n_clips = len(starts)
  non_foot_idx = torch.tensor(NON_FOOT_INDICES, device=device, dtype=torch.long)

  selected_ids = (
    list(range(n_clips))
    if (max_clips is None or max_clips >= n_clips)
    else np.linspace(0, n_clips - 1, max_clips, dtype=int).tolist()
  )
  selected_ids.sort(key=lambda i: int(lengths[i]))

  per_clip_indexed: list[tuple[int, dict]] = []
  diag_accum: dict[str, list[float]] = {}
  active_fsq_codes: list[torch.Tensor] = []

  with torch.no_grad():
    for off in range(0, len(selected_ids), env.num_envs):
      batch_ids = selected_ids[off : off + env.num_envs]
      n = len(batch_ids)
      padded_ids = batch_ids + [batch_ids[-1]] * (env.num_envs - n)
      frames0 = [int(starts[i]) for i in padded_ids]
      clip_lens = torch.tensor(
        [int(lengths[i]) for i in padded_ids], device=device, dtype=torch.long
      )
      max_len = int(clip_lens[:n].max().item())

      env.reset()
      _place_batch(motion, env, frames0)

      history_buf: torch.Tensor | None = None
      if cfg.history_length > 1:
        init_obs = env.get_observations()
        init_rep = wm.representation.represent(init_obs["full_state"].to(device))
        init_aux = wm.representation.extract_aux_state(init_obs["full_state"].to(device))
        init_ctx = wm.sim_context.read(base)
        init_sensor = wm.representation.compute_actor_sensor(
          init_rep,
          init_ctx,
          sim_actor_obs=init_obs["actor"].to(device),
          aux_state=init_aux,
        )
        history_buf = init_sensor.unsqueeze(1).repeat(1, cfg.history_length, 1)

      alive = torch.ones(env.num_envs, dtype=torch.bool, device=device)
      failed_phc = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
      failed_mjlab = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
      sum_global = torch.zeros(env.num_envs, device=device)
      sum_local = torch.zeros(env.num_envs, device=device)
      sum_root_xy = torch.zeros(env.num_envs, device=device)
      sum_reanchor = torch.zeros(env.num_envs, device=device)
      steps_ran = torch.zeros(env.num_envs, dtype=torch.long, device=device)

      for step in range(max_len - 1):
        motion.time_steps.clamp_(max=motion.motion.time_step_total - 2)
        actor_td, history_buf = _build_eval_actor_td(env, wm, actor, history_buf)
        actions = actor(actor_td)
        active_diag = alive[:n] & ((step + 1) < clip_lens[:n])
        if active_diag.any():
          if getattr(actor, "quantizer", None) is not None and hasattr(actor, "encode"):
            active_fsq_codes.append(actor.encode(actor_td[:n][active_diag]).cpu())
          if step % 10 == 0:
            for k, v in actor.diagnostics(actor_td[:n][active_diag]).items():
              diag_accum.setdefault(k, []).append(float(v.detach().mean().item()))
        env.step(actions)

        ref_pos = motion.body_pos_w
        sim_pos = motion.robot_body_pos_w
        dist = (ref_pos - sim_pos).norm(dim=-1)
        local_dist = (
          (ref_pos - ref_pos[:, :1]) - (sim_pos - sim_pos[:, :1])
        ).norm(dim=-1)
        non_foot_mean = dist[:, non_foot_idx].mean(dim=-1)
        root_xy = (ref_pos[:, 0, :2] - sim_pos[:, 0, :2]).norm(dim=-1)
        reanchor = motion.metrics["error_body_pos"]

        z_err = (motion.anchor_pos_w[:, 2] - motion.robot_anchor_pos_w[:, 2]).abs()
        ref_gz = 2.0 * (motion.anchor_quat_w[:, 1:3] ** 2).sum(dim=-1) - 1.0
        sim_gz = 2.0 * (motion.robot_anchor_quat_w[:, 1:3] ** 2).sum(dim=-1) - 1.0
        mjlab_bad = (z_err > 0.25) | ((ref_gz - sim_gz).abs() > 0.8)

        still_in_clip = (step + 1) < clip_lens
        active = alive & still_in_clip
        sum_global[active] += dist[active].mean(dim=-1)
        sum_local[active] += local_dist[active].mean(dim=-1)
        sum_root_xy[active] += root_xy[active]
        sum_reanchor[active] += reanchor[active]
        steps_ran[active] += 1

        phc_bad = active & (non_foot_mean > TERM_THRESHOLD)
        failed_phc |= phc_bad
        failed_mjlab |= active & mjlab_bad
        alive = active & ~phc_bad
        if not alive[:n].any():
          break

      for j in range(n):
        cid = batch_ids[j]
        length = max(1, int(steps_ran[j].item()))
        per_clip_indexed.append(
          (
            cid,
            {
              "name": names[cid],
              "length": int(lengths[cid]),
              "steps": length,
              "success_phc": not bool(failed_phc[j].item()),
              "success_mjlab_anchor": not bool(failed_mjlab[j].item()),
              "global_mpjpe_mm": float(sum_global[j].item() / length * 1000.0),
              "local_mpjpe_mm": float(sum_local[j].item() / length * 1000.0),
              "root_xy_mm": float(sum_root_xy[j].item() / length * 1000.0),
              "reanchor_mpjpe_mm": float(sum_reanchor[j].item() / length * 1000.0),
            },
          )
        )

  per_clip = [rec for _, rec in sorted(per_clip_indexed, key=lambda x: x[0])]
  succ = [c for c in per_clip if c["success_phc"]]
  diagnostics_summary = {
    k: round(float(np.mean(vals)), 3) for k, vals in diag_accum.items() if vals
  }
  if active_fsq_codes and getattr(actor, "quantizer", None) is not None:
    pooled_codes = torch.cat(active_fsq_codes, dim=0).to(device)
    diagnostics_summary["FSQ/perplexity"] = round(
      float(actor.quantizer.calculate_perplexity(pooled_codes).item()), 3
    )

  return {
    "label": label,
    "ckpt": str(ckpt),
    "actor_type": actor_type_name(cfg.actor),
    "goal_mode": cfg.goal_mode,
    "include_rel_pos": cfg.include_rel_pos,
    "num_clips": len(per_clip),
    "success_count": len(succ),
    "success_rate_pct": round(100.0 * len(succ) / len(per_clip), 2),
    "mjlab_anchor_success_pct": round(
      100.0 * sum(1 for c in per_clip if c["success_mjlab_anchor"]) / len(per_clip), 2
    ),
    "global_mpjpe_mm_all": round(
      float(np.mean([c["global_mpjpe_mm"] for c in per_clip])), 1
    ),
    "local_mpjpe_mm_all": round(
      float(np.mean([c["local_mpjpe_mm"] for c in per_clip])), 1
    ),
    "root_xy_mm_all": round(float(np.mean([c["root_xy_mm"] for c in per_clip])), 1),
    "reanchor_mpjpe_mm_all": round(
      float(np.mean([c["reanchor_mpjpe_mm"] for c in per_clip])), 1
    ),
    "global_mpjpe_mm_succ": (
      round(float(np.mean([c["global_mpjpe_mm"] for c in succ])), 1) if succ else None
    ),
    "local_mpjpe_mm_succ": (
      round(float(np.mean([c["local_mpjpe_mm"] for c in succ])), 1) if succ else None
    ),
    "root_xy_mm_succ": (
      round(float(np.mean([c["root_xy_mm"] for c in succ])), 1) if succ else None
    ),
    "diagnostics": diagnostics_summary,
    "per_clip": per_clip,
  }


def evaluate_checkpoints(
  ckpts: list[Path],
  labels: list[str] | None = None,
  *,
  motion_dir: Path | None = None,
  num_envs: int = 46,
  max_clips: int | None = None,
  out: Path | None = None,
  append: bool = False,
  actor_plugin: str | None = None,
) -> list[dict]:
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env = build_eval_env(device=device, num_envs=num_envs, motion_dir=motion_dir)
  names = labels or [p.parent.name for p in ckpts]
  results: list[dict] = []
  try:
    for ckpt, label in zip(ckpts, names, strict=True):
      res = evaluate_checkpoint(
        ckpt,
        label,
        env,
        device,
        max_clips=max_clips,
        actor_plugin=actor_plugin,
      )
      results.append(res)
      print(
        json.dumps(
          {k: v for k, v in res.items() if k != "per_clip"},
          indent=2,
          ensure_ascii=False,
        )
      )
  finally:
    env.close()
  if out is not None:
    out.parent.mkdir(parents=True, exist_ok=True)
    to_write = results
    if append and out.is_file():
      try:
        prior = json.loads(out.read_text())
        if not isinstance(prior, list):
          prior = [prior]
        new_labels = {r["label"] for r in results}
        to_write = [r for r in prior if r.get("label") not in new_labels] + results
      except (OSError, json.JSONDecodeError):
        to_write = results
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(to_write, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
  return results

"""SuperMimic training runner for SMPL trackers with pluggable actors."""

from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import torch
import tyro
import wandb
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
)
from supermimic.models import Dynamics, build_mlp
from supermimic.replay_buffer import ReplayBuffer
from supermimic.runners.supermimic_runner import (
  Ratio,
  SuperMimicRunner,
  SuperMimicRunnerCfg,
  WorldModel,
  load_wandb_checkpoint,
)
from supermimic.sim_context import SimContext
from supermimic.utils.helpers import unpack_obs_dims
from supermimic.utils.logger import Logger

from smpl_mimic import config
from smpl_mimic.actors.base import ActorSpec, BaseActorCfg, BaseTrackerActor
from smpl_mimic.actors.fsq_ae import BottleneckActorAECfg
from smpl_mimic.actors.registry import actor_type_name, build_actor_from_cfg
from smpl_mimic.engine.curriculum import TrackerCurriculumCfg, TrackerCurriculumController
from smpl_mimic.engine.optim import ModelEMA, compute_cosine_lr
from smpl_mimic.engine.policy_learner import SMPLActorCriticPolicyLearner
from smpl_mimic.wm.representation import (
  DEFAULT_FUTURE_STEPS,
  create_smpl_representation,
  extract_action_scale_offset,
  make_smpl_motion_task,
)
from smpl_mimic.wm.rewards import PHC_TRACK_MAX
from smpl_mimic.wm.wm_learner import SMPLWorldModelEnv, SMPLWorldModelLearner


def _atomic_save(obj: object, path: Path) -> None:
  tmp = path.with_suffix(path.suffix + ".tmp")
  torch.save(obj, tmp)
  os.replace(tmp, path)


@dataclass
class SMPLTrackerRunnerCfg(SuperMimicRunnerCfg):
  """SMPL tracker training configuration decoupled from specific actor architectures."""

  wandb_project: str = "smpl-supermimic"
  max_iterations: int = 100000
  representation: str = "maxcoord"
  actor_obs: str = "rep_state"
  history_length: int = 1
  actor: Annotated[BaseActorCfg, tyro.conf.Suppress] = field(
    default_factory=BottleneckActorAECfg
  )
  actor_plugin: Annotated[str | None, tyro.conf.Suppress] = None
  include_rel_pos: bool = True
  goal_mode: Literal["joint_window", "maxcoord_3d"] = "joint_window"
  future_steps: tuple[int, ...] = DEFAULT_FUTURE_STEPS
  reward_mode: Literal["phc", "beyondmimic"] = "phc"
  action_noise_std: float = 0.1
  spike_abs_thresh: float = 25.0
  spike_rel_thresh: float = 15.0
  spike_warmup_steps: int = 50
  lr_schedule: Literal["constant", "cosine"] = "cosine"
  lr_min_ratio: float = 0.25
  lr_decay_start_frac: float = 0.3
  ema_decay: float = 0.995
  snapshot_interval: int = 10000
  init_wm_path: Path | None = None
  init_actor_path: Path | None = None
  init_critic_path: Path | None = None
  min_buffer_transitions: int = 0
  actor_lr: float | None = None
  wm_lr: float | None = None
  action_rate_weight: float = 0.1
  pos_sharp_coef: float = 100.0
  pos_wide_coef: float = 10.0
  pos_anchor_coef: float = 4.0
  rot_sharp_coef: float = 10.0
  rot_wide_coef: float = 1.0
  pos_anchor_weight: float = 0.07
  curriculum: TrackerCurriculumCfg = field(default_factory=TrackerCurriculumCfg)
  auto_eval_interval: int = 0
  auto_eval_prefix: str = "eval"
  auto_eval_out: Path | None = None


def build_smpl_world_model(
  cfg: SMPLTrackerRunnerCfg, env, device: str
) -> WorldModel:
  """Construct :class:`SMPLMaxCoordRepresentation` and ``Dynamics`` sized to ``env``."""
  if cfg.history_length > 1 and cfg.actor_obs != "proprio":
    raise RuntimeError("history_length > 1 requires actor_obs='proprio'")

  obs, _ = env.reset()
  num_full_state, num_goals = unpack_obs_dims(obs)
  num_actions = env.num_actions

  sim_context = SimContext.from_env(env.unwrapped)
  default_joint_pos = env.unwrapped.scene["robot"].data.default_joint_pos[0].to(device)
  representation = create_smpl_representation(
    num_full_state,
    num_actions,
    env.unwrapped.step_dt,
    env.unwrapped.cfg.decimation,
    default_joint_pos,
    actor_obs_mode=cfg.actor_obs,  # type: ignore[arg-type]
    include_rel_pos=cfg.include_rel_pos,
    reward_mode=cfg.reward_mode,
    action_rate_weight=cfg.action_rate_weight,
    pos_sharp_coef=cfg.pos_sharp_coef,
    pos_wide_coef=cfg.pos_wide_coef,
    pos_anchor_coef=cfg.pos_anchor_coef,
    rot_sharp_coef=cfg.rot_sharp_coef,
    rot_wide_coef=cfg.rot_wide_coef,
    pos_anchor_weight=cfg.pos_anchor_weight,
    goal_mode=cfg.goal_mode,
    future_steps=cfg.future_steps,
  ).to(device)
  representation.bind(env.unwrapped, sim_context)

  action_scale, action_offset = extract_action_scale_offset(env)
  dynamics = Dynamics(
    representation,
    num_actions,
    sim_context.output_dim,
    action_scale,
    action_offset,
    hidden_dims=cfg.dynamics_hidden_dims,
  ).to(device)

  return WorldModel(
    representation=representation,
    dynamics=dynamics,
    sim_context=sim_context,
    num_goals=representation.resolved_wm_goal_dim(num_goals),
    num_actions=num_actions,
  )


def build_smpl_actor_spec(cfg: SMPLTrackerRunnerCfg, wm: WorldModel) -> ActorSpec:
  """Build :class:`ActorSpec` describing observation, history, goal, and action dims."""
  rep = wm.representation
  assert hasattr(rep, "resolved_actor_goal_dim")
  obs_dim = (
    rep.rep_state_dim
    if cfg.actor_obs == "rep_state"
    else rep.proprio_obs_dim(wm.num_actions)
  )
  motion_task = make_smpl_motion_task(rep, wm.num_goals)  # type: ignore[arg-type]
  return ActorSpec(
    obs_dim=obs_dim,
    history_length=cfg.history_length,
    action_dim=wm.num_actions,
    task_specs=(motion_task,),
  )


def build_smpl_actor(
  cfg: SMPLTrackerRunnerCfg, wm: WorldModel, device: str
) -> BaseTrackerActor:
  """Instantiate the configured :class:`BaseTrackerActor` on ``device``."""
  spec = build_smpl_actor_spec(cfg, wm)
  return build_actor_from_cfg(cfg.actor, spec, device)


class SMPLTrackerRunner(SuperMimicRunner):
  """SuperMimic runner for accelerated SMPL tracker training with pluggable actors."""

  cfg: SMPLTrackerRunnerCfg  # type: ignore[assignment]

  def __init__(
    self,
    env,
    cfg: SMPLTrackerRunnerCfg,
    task_id: str,
    registry_name: str | None = None,
    device: str = "cuda:0",
  ) -> None:
    self.env = env
    self.cfg = cfg
    self.task_id = task_id
    self.registry_name = registry_name
    self.device = device
    self._last_actor_td = None

    self._init_common()
    self._init_policy()

    self.logger = Logger(
      run_name=cfg.run_name,
      num_envs=env.num_envs,
      max_episode_length=env.max_episode_length,
      device=device,
    )

  def _init_common(self) -> None:
    wm = build_smpl_world_model(self.cfg, self.env, self.device)
    self._wm = wm
    self._representation = wm.representation
    self._dynamics = wm.dynamics
    self._sim_context = wm.sim_context
    self._num_goals = wm.num_goals
    self._num_actions = wm.num_actions

    if self.cfg.wandb_run_path is not None:
      load_wandb_checkpoint(self.cfg.wandb_run_path, wm, self.device)
    if self.cfg.init_wm_path is not None:
      wm_bundle = torch.load(
        self.cfg.init_wm_path, map_location=self.device, weights_only=True
      )
      self._wm.load_bundle(wm_bundle)
      print(f"[INFO] Loaded world model from {self.cfg.init_wm_path}")
    if self.cfg.wm_lr is not None:
      self.cfg.wm.lr = float(self.cfg.wm_lr)

    self.action_manager = self.env.unwrapped.action_manager
    self.motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    self.motion = self.motion_cmd.motion

    self.replay_buffer = ReplayBuffer(
      schema=self._buffer_schema(),
      buffer_size=self.cfg.buffer_size,
      num_envs=self.env.num_envs,
      device=self.device,
    )
    self.world_model_learner = SMPLWorldModelLearner(
      self._dynamics, self._representation, self.cfg.wm, device=self.device
    )
    self._pending_norm_updates = []
    self._sim_history = None

  def _init_policy(self) -> None:
    actor = build_smpl_actor(self.cfg, self._wm, self.device)
    if self.cfg.init_actor_path is not None:
      actor.load_state_dict(
        torch.load(
          self.cfg.init_actor_path, map_location=self.device, weights_only=True
        ),
        strict=True,
      )
      print(f"[INFO] Loaded actor from {self.cfg.init_actor_path}")

    actor_slot_mix = getattr(self.cfg.actor, "slot_mix", None)
    if isinstance(actor_slot_mix, dict):
      self._active_task_specs = [
        ts for ts in actor.task_specs if actor_slot_mix.get(ts.name, 0.0) > 0.0
      ]
    else:
      self._active_task_specs = list(actor.task_specs)

    _, critic_input_dim = self._policy_input_dims()
    critic = build_mlp(
      critic_input_dim,
      self.cfg.critic_hidden_dims,
      output_dim=1,
    ).to(self.device)
    if self.cfg.init_critic_path is not None:
      critic.load_state_dict(
        torch.load(
          self.cfg.init_critic_path, map_location=self.device, weights_only=True
        ),
        strict=True,
      )
      print(f"[INFO] Loaded critic from {self.cfg.init_critic_path}")

    policy_cfg = self.cfg.policy
    if self.cfg.actor_lr is not None:
      policy_cfg.lr = float(self.cfg.actor_lr)
    self.wm_env = SMPLWorldModelEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      batch_size=policy_cfg.batch_size,
      replay_buffer=self.replay_buffer,
      task_specs=self._active_task_specs,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      device=self.device,
    )
    if self.cfg.reward_mode == "phc":
      self.wm_env.max_step_reward = self._representation.dt * PHC_TRACK_MAX

    if torch.cuda.is_available():
      self.wm_env.step = torch.compile(self.wm_env.step)
      self.wm_env.reset = torch.compile(self.wm_env.reset)

    self._configure_reset_sampling()

    if isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
      self.policy_learner = SMPLActorCriticPolicyLearner(
        actor,
        critic,
        self.wm_env,
        policy_cfg,
        device=self.device,
        spike_abs_thresh=self.cfg.spike_abs_thresh,
        spike_rel_thresh=self.cfg.spike_rel_thresh,
        spike_warmup_steps=self.cfg.spike_warmup_steps,
      )
    else:
      self.policy_learner = BpttPolicyLearner(
        actor, self.wm_env, policy_cfg, device=self.device
      )
    self.actor_ema: ModelEMA | None = (
      ModelEMA(actor, decay=self.cfg.ema_decay) if self.cfg.ema_decay > 0.0 else None
    )
    self.curriculum_ctrl: TrackerCurriculumController | None = (
      TrackerCurriculumController(self.cfg.curriculum, self.cfg.max_iterations)
      if self.cfg.curriculum.enabled
      else None
    )
    if self.curriculum_ctrl is not None:
      self._apply_curriculum_state(self.curriculum_ctrl.state(0))

  def _apply_curriculum_state(self, c_state) -> None:
    self.cfg.action_noise_std = float(c_state.action_noise_std)
    if hasattr(self.policy_learner, "set_lr"):
      self.policy_learner.set_lr(c_state.actor_lr, c_state.critic_lr)
    if hasattr(self.world_model_learner, "set_lr"):
      self.world_model_learner.set_lr(c_state.wm_lr)
    self._representation.set_reward_params(
      action_rate_weight=c_state.action_rate_weight,
      pos_sharp_coef=c_state.pos_sharp_coef,
      pos_wide_coef=c_state.pos_wide_coef,
      pos_anchor_coef=c_state.pos_anchor_coef,
      rot_sharp_coef=c_state.rot_sharp_coef,
      rot_wide_coef=c_state.rot_wide_coef,
      pos_anchor_weight=c_state.pos_anchor_weight,
    )
    if self._sampler is not None:
      self._sampler.cfg.explore = float(c_state.sampler_explore)

  def _uniform_sampler_return(self) -> float | None:
    if self._sampler is None:
      return None
    visited = self._sampler.count > 0
    if not bool(visited.any()):
      return None
    return float((self._sampler.value[visited].mean() / self._sampler.v_max).item())

  def _compute_scheduled_lr(self, step: int) -> float:
    return compute_cosine_lr(
      step,
      self.cfg.max_iterations,
      self.cfg.policy.lr,
      schedule=self.cfg.lr_schedule,
      min_ratio=self.cfg.lr_min_ratio,
      decay_start_frac=self.cfg.lr_decay_start_frac,
    )

  def _create_log_dir(self, *extra_parts: str) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_group = self.cfg.run_name or self.task_id
    log_dir = config.RESULTS_DIR / "runs" / run_group / timestamp / Path(*extra_parts)
    log_dir.mkdir(parents=True, exist_ok=True)
    meta = {
      "task_id": self.task_id,
      "run_name": self.cfg.run_name,
      "actor_type": actor_type_name(self.cfg.actor),
      "actor_plugin": self.cfg.actor_plugin,
      "actor_cfg": asdict(self.cfg.actor),
      "include_rel_pos": self.cfg.include_rel_pos,
      "goal_mode": self.cfg.goal_mode,
      "future_steps": list(self.cfg.future_steps),
      "reward_mode": self.cfg.reward_mode,
      "actor_obs": self.cfg.actor_obs,
      "history_length": self.cfg.history_length,
      "critic_hidden_dims": list(self.cfg.critic_hidden_dims),
      "dynamics_hidden_dims": list(self.cfg.dynamics_hidden_dims),
      "action_noise_std": self.cfg.action_noise_std,
      "lr_schedule": self.cfg.lr_schedule,
      "lr_min_ratio": self.cfg.lr_min_ratio,
      "ema_decay": self.cfg.ema_decay,
      "spike_abs_thresh": self.cfg.spike_abs_thresh,
      "spike_rel_thresh": self.cfg.spike_rel_thresh,
      "snapshot_interval": self.cfg.snapshot_interval,
      "init_actor_path": (
        str(self.cfg.init_actor_path) if self.cfg.init_actor_path is not None else None
      ),
      "action_rate_weight": self.cfg.action_rate_weight,
      "pos_sharp_coef": self.cfg.pos_sharp_coef,
      "pos_wide_coef": self.cfg.pos_wide_coef,
      "pos_anchor_coef": self.cfg.pos_anchor_coef,
      "rot_sharp_coef": self.cfg.rot_sharp_coef,
      "rot_wide_coef": self.cfg.rot_wide_coef,
      "pos_anchor_weight": self.cfg.pos_anchor_weight,
      "curriculum": asdict(self.cfg.curriculum),
    }
    (log_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[INFO] Logging to {log_dir}")
    return log_dir

  def _init_wandb(self, log_dir: Path, name_suffix: str = "") -> None:
    wandb_config = {
      "env_cfg": asdict(self.env.cfg),
      "runner_cfg": asdict(self.cfg),
    }
    default_name = f"{self.task_id}{name_suffix}-{log_dir.name}"
    wandb.init(
      project=self.cfg.wandb_project,
      name=self.cfg.run_name or default_name,
      dir=str(log_dir),
      config=wandb_config,
    )

  def step(self) -> int:
    with torch.inference_mode():
      obs = self.env.get_observations()
      curr_states = obs["full_state"].to(self.device)
      sim_actor_obs = obs["actor"].to(self.device)
      motion_times = self.motion_cmd.time_steps.to(self.device).clone()

      rep_state = self._representation.represent(curr_states)
      aux_state = self._representation.extract_aux_state(curr_states)
      sim_ctx = self._sim_context.read(self.env.unwrapped)
      actor_td = self._build_sim_obs_td(
        rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx
      )
      self._last_actor_td = actor_td

      actions = self.policy_learner.actor(actor_td)
      if self.cfg.action_noise_std > 0.0:
        actions = actions + torch.randn_like(actions) * self.cfg.action_noise_std

      extra_fields = {"sim_ctx": sim_ctx}
      if self._stores_actor_obs:
        extra_fields["actor_obs"] = sim_actor_obs

      next_obs, rewards, dones, extras = self._step_and_store(
        actions,
        curr_states,
        actor_td=actor_td,
        extra_fields=extra_fields,
      )
      self._advance_sim_history(next_obs["actor"].to(self.device), dones)
      terminated = self.env.unwrapped.termination_manager.terminated
      self.logger.process_env_step(rewards, terminated, extras)

      if self._sampler is not None:
        manager = self.env.unwrapped.termination_manager
        truncated = manager.time_outs.to(self.device, torch.bool)
        clip_end = manager.get_term("motion_end").to(self.device, torch.bool)
        weights = self._sampler.record(
          motion_times,
          rewards,
          terminated.to(self.device, torch.bool) & ~truncated,
          clip_end,
          truncated & ~clip_end,
        )
        if weights is not None:
          self.motion_cmd.set_sampling_distribution(weights)

    self._flush_normalization()
    return self.env.num_envs

  def run(self) -> None:
    log_dir = self._create_log_dir()
    self._init_wandb(log_dir)

    self.env.reset()
    self._seed_sim_history()

    should_train = Ratio(
      self.env.num_envs
      / self.cfg.wm.num_batches
      / self.cfg.wm.batch_size
      / self.cfg.wm.horizon
      * self.cfg.replay_ratio
    )

    num_collected_steps = 0
    start_time = time.time()
    wm_learn_time = 0.0
    policy_learn_time = 0.0
    loss_dict: dict[str, torch.Tensor] = {}
    log_count = 0
    uploader = ThreadPoolExecutor(max_workers=1)
    upload: Future | None = None
    reward_ema: float | None = None
    best_reward = -float("inf")
    best_pre_ret = -float("inf")
    best_phase3_score = -float("inf")
    eval_proc: subprocess.Popen | None = None
    eval_out = self.cfg.auto_eval_out or (log_dir / "eval_auto.json")

    for step in range(self.cfg.max_iterations):
      num_collected_steps += self.step()
      ran_policy_update = False

      n_updates = should_train(step)
      if self.curriculum_ctrl is None and n_updates > 0:
        if hasattr(self.policy_learner, "set_lr"):
          self.policy_learner.set_lr(self._compute_scheduled_lr(step))
        if hasattr(self.world_model_learner, "set_lr"):
          self.world_model_learner.set_lr(
            compute_cosine_lr(
              step,
              self.cfg.max_iterations,
              self.cfg.wm.lr,
              schedule=self.cfg.lr_schedule,
              min_ratio=self.cfg.lr_min_ratio,
              decay_start_frac=self.cfg.lr_decay_start_frac,
            )
          )

      for _ in range(n_updates):
        if self.replay_buffer.num_transitions < max(
          self.cfg.wm.horizon, self.cfg.min_buffer_transitions
        ):
          continue
        data = (
          self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
          for _ in range(self.cfg.wm.num_batches)
        )
        start_wm_time = time.time()
        wm_logs = self.world_model_learner.update(data)
        wm_learn_time += time.time() - start_wm_time

        start_policy_time = time.time()
        policy_logs = self.policy_learner.update()
        policy_learn_time += time.time() - start_policy_time
        ran_policy_update = True

        loss_dict.update(wm_logs)
        loss_dict.update(policy_logs)

      if ran_policy_update and self.actor_ema is not None:
        skipped = float(loss_dict.get("Policy/spike_skipped", 0.0))
        if skipped == 0.0:
          self.actor_ema.update(self.policy_learner.actor)

      if step % self.cfg.log_interval == 0:
        actor = self.policy_learner.actor
        diag_fn = getattr(actor, "diagnostics", None)
        if callable(diag_fn) and self._last_actor_td is not None:
          loss_dict.update(diag_fn(self._last_actor_td))

        if (
          "Policy/reward" in loss_dict
          and float(loss_dict.get("Policy/spike_skipped", 0.0)) == 0.0
        ):
          r_val = float(loss_dict["Policy/reward"])
          if math.isfinite(r_val):
            reward_ema = r_val if reward_ema is None else 0.9 * reward_ema + 0.1 * r_val

        ep_len = (
          statistics.mean(self.logger.lenbuffer)
          if len(self.logger.lenbuffer) > 0
          else None
        )
        uni_ret = self._uniform_sampler_return()

        if self.curriculum_ctrl is not None:
          wm_val = float(loss_dict["Loss/state"]) if "Loss/state" in loss_dict else None
          spk_val = float(loss_dict.get("Policy/spike_skipped", 0.0))
          c_state = self.curriculum_ctrl.observe(
            step,
            wm_loss=wm_val,
            ep_len=ep_len,
            uniform_ret=uni_ret,
            spike_skipped=spk_val,
          )
          self._apply_curriculum_state(c_state)
          loss_dict["Curriculum/progress"] = c_state.progress
          loss_dict["Curriculum/noise_std"] = c_state.action_noise_std
          loss_dict["Curriculum/pos_sharp"] = c_state.pos_sharp_coef
          loss_dict["Curriculum/rot_sharp"] = c_state.rot_sharp_coef
          loss_dict["Curriculum/act_rate"] = c_state.action_rate_weight
          loss_dict["Curriculum/explore"] = c_state.sampler_explore
          loss_dict["Curriculum/lr_e4"] = c_state.actor_lr * 1e4
          loss_dict["Curriculum/uniform_ret"] = uni_ret if uni_ret is not None else 0.0

        elapsed = time.time() - start_time
        collect_time = elapsed - (wm_learn_time + policy_learn_time)
        self.logger.log(
          it=log_count,
          total_it=self.cfg.max_iterations // self.cfg.log_interval,
          collect_time=collect_time,
          wm_learn_time=wm_learn_time,
          policy_learn_time=policy_learn_time,
          loss_dict=loss_dict,
          num_collected_steps=num_collected_steps,
        )
        log_count += 1
        start_time = time.time()
        wm_learn_time = 0.0
        policy_learn_time = 0.0
        num_collected_steps = 0

      is_final = step == self.cfg.max_iterations - 1
      if step % self.cfg.save_interval == 0 or is_final:
        if upload is not None:
          upload.result()
        _atomic_save(self._wm.bundle(), log_dir / "world_model.pt")
        _atomic_save(self.policy_learner.actor.state_dict(), log_dir / "actor.pt")
        critic = getattr(self.policy_learner, "critic", None)
        if critic is not None:
          _atomic_save(critic.state_dict(), log_dir / "critic.pt")
        if self.actor_ema is not None:
          _atomic_save(self.actor_ema.state_dict(), log_dir / "actor_ema.pt")

        if self.curriculum_ctrl is not None:
          ep_len_now = (
            statistics.mean(self.logger.lenbuffer)
            if len(self.logger.lenbuffer) > 0
            else 0.0
          )
          uni_now = self._uniform_sampler_return()
          save_best = False
          if step >= 10000 and ep_len_now >= 110.0:
            if self.curriculum_ctrl.progress < 0.98:
              if uni_now is not None and uni_now > best_pre_ret:
                best_pre_ret = uni_now
                save_best = True
            else:
              p3_score = 0.5 * ((reward_ema or 0.0) / PHC_TRACK_MAX) + 0.5 * (
                uni_now or 0.0
              )
              if p3_score > best_phase3_score:
                best_phase3_score = p3_score
                save_best = True
        else:
          save_best = (
            step >= 2000 and reward_ema is not None and reward_ema > best_reward
          )
          if save_best and reward_ema is not None:
            best_reward = reward_ema

        if save_best:
          _atomic_save(self.policy_learner.actor.state_dict(), log_dir / "actor_best.pt")
          _atomic_save(self._wm.bundle(), log_dir / "world_model_best.pt")
          if self.actor_ema is not None:
            _atomic_save(self.actor_ema.state_dict(), log_dir / "actor_ema_best.pt")

        if (
          step > 0
          and self.cfg.snapshot_interval > 0
          and step % self.cfg.snapshot_interval == 0
        ):
          tag = f"{step // 1000:03d}k"
          _atomic_save(
            self.policy_learner.actor.state_dict(), log_dir / f"actor_{tag}.pt"
          )
          if self.actor_ema is not None:
            _atomic_save(self.actor_ema.state_dict(), log_dir / f"actor_ema_{tag}.pt")

      should_auto_eval = (
        self.cfg.auto_eval_interval > 0
        and ((step > 0 and step % self.cfg.auto_eval_interval == 0) or is_final)
      )
      if should_auto_eval:
        step_label = step + 1 if is_final else step
        tag = f"{step_label // 1000:03d}k"
        ckpt_to_eval = log_dir / (
          "actor_ema.pt" if self.actor_ema is not None else "actor.pt"
        )
        snap_ema = log_dir / f"actor_ema_{tag}.pt"
        if snap_ema.is_file():
          ckpt_to_eval = snap_ema
        if is_final and eval_proc is not None and eval_proc.poll() is None:
          eval_proc.wait(timeout=300)
        if eval_proc is None or eval_proc.poll() is not None:
          with (log_dir / "auto_eval.log").open("ab") as efh:
            eval_proc = subprocess.Popen(
              [
                sys.executable,
                "-m",
                "smpl_mimic.cli.eval",
                "--ckpts",
                str(ckpt_to_eval),
                "--labels",
                f"{self.cfg.auto_eval_prefix}_{tag}",
                "--out",
                str(eval_out),
                "--append",
              ],
              stdout=efh,
              stderr=subprocess.STDOUT,
            )

    if self.cfg.auto_eval_interval > 0:
      if eval_proc is not None and eval_proc.poll() is None:
        eval_proc.wait(timeout=300)
      best_ema = log_dir / "actor_ema_best.pt"
      if best_ema.is_file():
        with (log_dir / "auto_eval.log").open("ab") as efh:
          subprocess.run(
            [
              sys.executable,
              "-m",
              "smpl_mimic.cli.eval",
              "--ckpts",
              str(best_ema),
              "--labels",
              f"{self.cfg.auto_eval_prefix}_best",
              "--out",
              str(eval_out),
              "--append",
            ],
            stdout=efh,
            stderr=subprocess.STDOUT,
            check=False,
          )

    uploader.shutdown()
    self._cleanup()

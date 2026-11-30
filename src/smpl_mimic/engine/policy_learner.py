"""CUDA-graph-safe Actor-Critic BPTT learner with gradient spike-skip & decoupled clip."""

from __future__ import annotations

import torch
import torch.nn as nn
from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.learners.learner_utils import CapturedUpdate
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
)
from tensordict import TensorDict

from smpl_mimic.engine.optim import build_capturable_optimizers


class SMPLActorCriticPolicyLearner(ActorCriticPolicyLearner):
  """ActorCriticPolicyLearner with branchless gradient spike-skip, decoupled clipping,
  and in-place tensor LR scheduling compatible with CUDA graphs and custom actors.
  """

  def __init__(
    self,
    policy: nn.Module,
    critic: nn.Module,
    wm_env: WorldModelEnv,
    cfg: ActorCriticPolicyLearnerCfg,
    device: str = "cpu",
    *,
    spike_abs_thresh: float = 25.0,
    spike_rel_thresh: float = 15.0,
    spike_warmup_steps: int = 50,
    spike_ema_decay: float = 0.98,
  ) -> None:
    super().__init__(policy, critic, wm_env, cfg, device)
    self.device = device
    self.actor_lr = torch.tensor(float(cfg.lr), device=device, dtype=torch.float32)
    self.critic_lr = torch.tensor(float(cfg.lr), device=device, dtype=torch.float32)
    self._adam_opt, self._muon_opt, self._adam_params = build_capturable_optimizers(
      [self.actor],
      self.actor_lr,
      betas=(0.9, cfg.beta2),
      device=device,
    )
    self.actor_optimizers = [
      opt for opt in (self._adam_opt, self._muon_opt) if opt is not None
    ]
    critic_adam, critic_muon, _ = build_capturable_optimizers(
      [self.critic],
      self.critic_lr,
      betas=(0.9, 0.999),
      device=device,
    )
    self.critic_optimizers = [
      opt for opt in (critic_adam, critic_muon) if opt is not None
    ]

    self._grad_norm_ema = torch.tensor(1.0, device=device, dtype=torch.float32)
    self._update_step = torch.tensor(0, device=device, dtype=torch.int64)
    self._spike_abs_thresh = float(spike_abs_thresh)
    self._spike_rel_thresh = float(spike_rel_thresh)
    self._spike_warmup_steps = int(spike_warmup_steps)
    self._spike_ema_decay = float(spike_ema_decay)

    self._captured_update = CapturedUpdate(self._update_from, self._graph_state)

  def set_lr(self, lr: float, critic_lr: float | None = None) -> None:
    """Update actor and critic learning rates in-place without invalidating CUDA graphs."""
    self.actor_lr.fill_(float(lr))
    self.critic_lr.fill_(float(lr if critic_lr is None else critic_lr))

  def _step_actor_with_spike_guard(
    self, loss: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    for optimizer in self.actor_optimizers:
      optimizer.zero_grad(set_to_none=True)
    loss.backward()

    grads = [p.grad for p in self.actor_params if p.grad is not None]
    if not grads:
      zero = torch.tensor(0.0, device=self.device, dtype=torch.float32)
      return zero, zero

    total_norm = torch.linalg.vector_norm(
      torch.stack([torch.linalg.vector_norm(g.detach()) for g in grads])
    )
    is_finite = torch.isfinite(total_norm)
    thresh = torch.clamp(
      self._grad_norm_ema * self._spike_rel_thresh, min=self._spike_abs_thresh
    )
    in_warmup = self._update_step < self._spike_warmup_steps
    keep = is_finite & (in_warmup | (total_norm <= thresh))

    safe_norm = torch.where(is_finite, total_norm, self._grad_norm_ema)
    new_ema = (
      self._grad_norm_ema * self._spike_ema_decay
      + safe_norm * (1.0 - self._spike_ema_decay)
    )
    self._grad_norm_ema.copy_(torch.where(keep, new_ema, self._grad_norm_ema))
    self._update_step.add_(1)

    if self._adam_params:
      torch.nn.utils.clip_grad_norm_(self._adam_params, max_norm=1.0)
      if self.cfg.grad_clip_value > 0:
        torch.nn.utils.clip_grad_value_(self._adam_params, self.cfg.grad_clip_value)

    for g in grads:
      g.copy_(torch.where(keep, g, torch.zeros_like(g)))

    if self._adam_params and self._adam_opt is not None:
      old_params = [p.detach().clone() for p in self._adam_params]
      saved_states: list[tuple[torch.Tensor, torch.Tensor]] = []
      for p in self._adam_params:
        st = self._adam_opt.state.get(p)
        if st:
          for v in st.values():
            if torch.is_tensor(v):
              saved_states.append((v, v.detach().clone()))
      self._adam_opt.step()
      with torch.no_grad():
        for p, old_p in zip(self._adam_params, old_params, strict=True):
          p.copy_(torch.where(keep, p, old_p))
        for state_t, old_state_t in saved_states:
          state_t.copy_(torch.where(keep, state_t, old_state_t))

    if self._muon_opt is not None:
      self._muon_opt.step(keep=keep)

    return total_norm.detach(), (~keep).float().detach()

  def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
    cfg = self.cfg
    obs = self.wm_env.reset(start)
    ret, aux_loss, survival = 0.0, 0.0, 1.0
    rollout: list[TensorDict] = []
    for t in range(cfg.horizon):
      actions = self._rollout_actor(obs)
      next_obs, reward, term_prob, _ = self.wm_env.step(actions)
      step = {"critic": obs["critic"], "reward": reward, "done": term_prob}
      rollout.append(TensorDict(step, batch_size=reward.shape).detach())
      ret = ret + cfg.gamma**t * survival * reward
      aux_loss = aux_loss + getattr(self.actor, "auxiliary_loss", lambda: 0.0)()
      if cfg.survival_masking:
        survival = survival * (1 - term_prob)
      obs = next_obs
    ret = ret + self._bootstrap(obs, survival, term_prob)
    loss = (-ret + aux_loss).mean()
    grad_norm, skipped = self._step_actor_with_spike_guard(loss)
    return {
      "return": ret.mean().detach(),
      "grad_norm": grad_norm,
      "spike_skipped": skipped,
      "grad_norm_ema": self._grad_norm_ema.detach().clone(),
      "lr": self.actor_lr.detach().clone(),
      **self._fit_critic(rollout, obs),
      **getattr(self.actor, "auxiliary_stats", lambda: {})(),
    }

  def _graph_state(self) -> list[torch.Tensor]:
    return super()._graph_state() + [
      self.actor_lr,
      self.critic_lr,
      self._grad_norm_ema,
      self._update_step,
    ]

"""CUDA-graph-safe SMPL WorldModelEnv (3D anchor termination) and WorldModelLearner."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from supermimic.envs.multi_task_world_model_env import MultiTaskWorldModelEnv
from supermimic.learners.learner_utils import CapturedUpdate, graph_state
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics
from supermimic.replay_buffer import ReplayBuffer
from supermimic.representations import StateRepresentation
from supermimic.tasks.task_spec import TaskSpec
from tensordict import TensorDict


class SMPLWorldModelEnv(MultiTaskWorldModelEnv):
  """MultiTaskWorldModelEnv adding optional 3D anchor drift soft termination."""

  def __init__(
    self,
    dynamics: Dynamics,
    representation: StateRepresentation,
    env: Any,
    batch_size: int,
    replay_buffer: ReplayBuffer,
    task_specs: list[TaskSpec],
    history_length: int,
    termination_softness: float,
    device: str = "cpu",
  ) -> None:
    super().__init__(
      dynamics=dynamics,
      representation=representation,
      env=env,
      batch_size=batch_size,
      replay_buffer=replay_buffer,
      task_specs=task_specs,
      history_length=history_length,
      termination_softness=termination_softness,
      device=device,
    )
    terms = env.unwrapped.cfg.terminations
    self._anchor_pos_3d_threshold: float | None = (
      float(terms["anchor_pos_3d"].params["threshold"])
      if "anchor_pos_3d" in terms
      else None
    )

  def _compute_term_prob(
    self,
    aux_state: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
  ) -> torch.Tensor:
    anchor_pos_w = ref_body_pos_w[:, self._anchor_index]
    anchor_quat_w = ref_body_quat_w[:, self._anchor_index]
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    height_error = (anchor_pos_w[..., 2] - root_pos[..., 2]).abs()
    ref_gravity_z = 2 * (anchor_quat_w[..., 1:3] ** 2).sum(-1) - 1.0
    root_gravity_z = 2 * (root_quat[..., 1:3] ** 2).sum(-1) - 1.0
    tilt_error = (ref_gravity_z - root_gravity_z).abs()
    normalized_error = torch.maximum(
      height_error / self._anchor_pos_threshold,
      tilt_error / self._anchor_ori_threshold,
    )
    if self._anchor_pos_3d_threshold is not None:
      # Small epsilon guarantees finite gradients at zero position error.
      pos_3d_error = torch.sqrt(
        (anchor_pos_w - root_pos).square().sum(dim=-1) + 1e-8
      )
      normalized_error = torch.maximum(
        normalized_error, pos_3d_error / self._anchor_pos_3d_threshold
      )
    return torch.sigmoid((normalized_error - 1.0) / self._termination_softness)


class SMPLWorldModelLearner(WorldModelLearner):
  """WorldModelLearner with 0-D tensor ``wm_lr`` compatible with CUDA graphs."""

  def __init__(
    self,
    dynamics: Dynamics,
    representation: StateRepresentation,
    cfg: WorldModelLearnerCfg,
    device: str = "cpu",
  ) -> None:
    from smpl_mimic.engine.optim import build_capturable_optimizers

    super().__init__(dynamics, representation, cfg, device=device)
    self.wm_lr = torch.tensor(float(cfg.lr), device=device, dtype=torch.float32)
    adam, muon, _ = build_capturable_optimizers([dynamics], self.wm_lr, device=device)
    self.optimizers = [adam, muon] if muon is not None else [adam]
    self._captured_update = CapturedUpdate(self._update_from, self._graph_state)

  def _graph_state(self) -> list[torch.Tensor]:
    return graph_state([self.dynamics, self.representation], self.optimizers) + [
      self.wm_lr
    ]

  def set_lr(self, lr: float) -> None:
    """Update world-model learning rate in-place without invalidating CUDA graphs."""
    self.wm_lr.fill_(float(lr))

  def update(self, data: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
    logs = super().update(data)
    logs["WM/lr_e4"] = self.wm_lr.detach() * 1e4
    return logs

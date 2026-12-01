# SMPL-SuperMimic (`smpl_mimic`)

**Accelerated whole-body SMPL motion tracker training on AMASS powered by SuperMimic differentiable world models, with a pluggable Actor interface.**

## Overview

`smpl_mimic` couples a self-contained 24-body / 69-DoF SMPL humanoid (`MuJoCo-Warp` via `mjlab`) with **SuperMimic**'s 8-step learned dynamics and 32-step imagined BPTT rollouts:

- **Zero-intrusion SMPL kinematics & simulation**: Built-in `smpl_humanoid.xml`, 3-hinge `SMPLAnalyticIK` with anatomical Euler branch disambiguation, `SMPLMaxCoordRepresentation` (`joint_window` or `maxcoord_3d` 3D body goals), and multi-scale world-frame PHC tracking rewards.
- **CUDA-graph-safe BPTT engine**: `CapturableMuon` + fused `Adam` decoupled optimization, branchless gradient spike guard, EMA actor weights, and metric-gated smooth cosine curriculum.
- **Pluggable Actor architecture**: Built-in GPC-style `BottleneckActorAE` (`fsq` discrete or `tanh` continuous latent bottleneck), plus a clean `BaseTrackerActor` + `@register_actor` plugin system so custom policy networks can be trained and evaluated without touching core engine code.

## Repository Layout

```text
smpl-supermimic/
├── pyproject.toml
├── third_party/
│   ├── supermimic/                    # Upstream HybridRobotics/supermimic (git submodule, editable)
│   └── mjlab_research/                # Upstream HybridRobotics/mjlab_research (git submodule, editable)
├── data/
│   └── amass_smpl/                    # Packed AMASS train/test sets (mjlab_train_11313, mjlab_test)
├── src/smpl_mimic/
│   ├── config.py                      # Paths & SMPL_MIMIC_* env overrides
│   ├── assets/mjcf/smpl_humanoid.xml  # Self-contained 24-body / 69-DoF SMPL MJCF
│   ├── sim/                           # SMPL robot entity & mjlab task registration
│   ├── wm/                            # Analytic IK, MaxCoord representation, rewards, WM learner
│   ├── actors/                        # BaseTrackerActor, @register_actor, BottleneckActorAE (FSQ/Tanh)
│   ├── engine/                        # CapturableMuon, curriculum, BPTT learner, SMPLTrackerRunner
│   ├── eval/                          # 138-clip AMASS closed-loop evaluation (PHC 0.5m)
│   └── cli/                           # Train & eval CLI modules
├── docs/
│   ├── TECHNICAL_CHOICES_AND_PITFALLS.md  # Architecture choices & engineering pitfalls
│   └── EXPERIMENT_LOG.md                  # 4 controlled 70k runs (ResMLP vs FSQ × physics)
├── scripts/
│   ├── train.py                       # Training entrypoint
│   ├── eval.py                        # AMASS-138 evaluation entrypoint
│   └── custom_actor_example.py        # Self-contained custom Residual MLP actor plugin example
└── tests/                             # Unit & GPU smoke tests
```

## Documentation

- **[`docs/TECHNICAL_CHOICES_AND_PITFALLS.md`](docs/TECHNICAL_CHOICES_AND_PITFALLS.md)**: Detailed rationale behind MaxCoord + 32-step differentiable world-model BPTT, 3-hinge SMPL analytic IK disambiguation, world-frame PHC rewards, CUDA-graph invariants, decoupled `CapturableMuon + Adam` spike guards, and metric-gated curriculum.
- **[`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md)**: Four controlled 70k-iteration AMASS-138 benchmarks (`custom_res_mlp` vs `fsq_ae (64×9)` under pre-alignment baseline and ProtoMotions-aligned `MuJoCo-Warp` physics, reaching up to `99.28%` PHC success and `43.1 mm` / `38.4 mm succ` Global MPJPE).

## Quick Start

### 1. Clone & Install Environment

Requires Python `3.13`, NVIDIA CUDA `12.6+` GPU, and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone --recursive https://github.com/jjd1123/smpl-supermimic.git
cd smpl-supermimic

# If you already cloned without --recursive:
# git submodule update --init --recursive

uv sync
```

Place (or symlink) your packed AMASS SMPL datasets under `data/amass_smpl/` (`mjlab_train_11313` and `mjlab_test`), or point `SMPL_MIMIC_DATA` to an existing data root:

```bash
ln -s /path/to/amass_smpl data/amass_smpl
# or: export SMPL_MIMIC_DATA=/path/to/data
```

### 2. Train Default GPC-Style FSQ Tracker (`64 x 9` levels, 3D Goals + Curriculum)

```bash
WANDB_MODE=offline MUJOCO_GL=egl .venv/bin/python scripts/train.py \
  --runner.run-name smpl-fsq64x9-3dgoal \
  --runner.goal-mode maxcoord_3d \
  --runner.curriculum.enabled True \
  --actor.bottleneck fsq \
  --actor.latent-dim 64 \
  --actor.num-fsq-levels 9
```

### 3. Define & Train Your Own Custom Actor

Subclass `BaseTrackerActor` and decorate its config with `@register_actor("my_actor")` in any external Python file (see [`scripts/custom_actor_example.py`](scripts/custom_actor_example.py)):

```python
from dataclasses import dataclass
import torch
from tensordict import TensorDict
from smpl_mimic.actors import ActorSpec, BaseActorCfg, BaseTrackerActor, build_mlp, register_actor


class MyActor(BaseTrackerActor):
  def __init__(self, spec: ActorSpec, hidden_dims: tuple[int, ...]) -> None:
    super().__init__(spec, init_normalizers=True)
    self.net = build_mlp(
      spec.flat_history_dim + spec.motion_goal_dim,
      hidden_dims,
      output_dim=spec.action_dim,
    )

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    hist = self.normalize_history(obs_td).flatten(start_dim=1)
    goal = self.normalize_goal(obs_td, "motion")
    return self.net(torch.cat([hist, goal], dim=-1))


@register_actor("my_actor")
@dataclass
class MyActorCfg(BaseActorCfg):
  hidden_dims: tuple[int, ...] = (1024, 512, 256)

  def build(self, spec: ActorSpec) -> MyActor:
    return MyActor(spec, hidden_dims=self.hidden_dims)
```

Launch training directly via `--actor-plugin`:

```bash
WANDB_MODE=offline MUJOCO_GL=egl .venv/bin/python scripts/train.py \
  --actor-plugin scripts/custom_actor_example.py \
  --actor-type custom_res_mlp \
  --actor.hidden-dim 1024 --actor.num-blocks 4 \
  --runner.run-name smpl-custom-resmlp
```

### 4. Evaluate on AMASS 138-Clip Test Pack

`scripts/eval.py` reads `meta.json` alongside each checkpoint, automatically reloads any `--actor-plugin`, reconstructs the exact actor architecture, and runs the PHC 0.5m closed-loop rollout benchmark:

```bash
MUJOCO_GL=egl .venv/bin/python scripts/eval.py \
  --ckpts results/runs/smpl-fsq64x9-3dgoal/<timestamp>/actor_ema_best.pt \
  --labels fsq64x9_3dgoal
```

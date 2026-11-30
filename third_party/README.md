# Upstream Dependencies (`third_party/`)

Both repositories under `third_party/` are clean, read-only upstream checkouts installed editable into the root `.venv`:

| Path | Upstream | Role |
|---|---|---|
| `third_party/supermimic` | `HybridRobotics/supermimic` | Differentiable world model, 32-step imagined rollout + BPTT, MaxCoord representation |
| `third_party/mjlab_research` | `HybridRobotics/mjlab_research` | MuJoCo-Warp vectorized environments, actuators, sensors, and motion tracking commands |

Do not edit files inside `third_party/`; all SMPL assets, kinematics, world-model adapters, and custom actor plugins live in `src/smpl_mimic/`.

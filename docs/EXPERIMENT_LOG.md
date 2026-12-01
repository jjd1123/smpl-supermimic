# SMPL-SuperMimic 实验记录（四组 70k 受控对照实验）

本文档记录 `smpl-supermimic` 在全量 **11,313 条 AMASS 训练集**（`mjlab_train_11313`）上进行的 **四组 70k 步严格受控对照实验**（2×2 因子设计：**Actor 架构** `custom_res_mlp` vs `fsq_ae 64×9` × **仿真物理参数** `对齐前基线` vs `ProtoMotions 对齐`）。所有其余早期探索性实验已从本记录中移除。

---

## 一、实验配置与评测协议

### 1. 硬件、软件与公共训练超参
- **硬件**：单张 NVIDIA H200 GPU（`CUDA_VISIBLE_DEVICES=1`，显存占用约 `9 ~ 16 GiB`）
- **软件栈**：Python `3.13.18`、`torch 2.14.1+cu126`、`mujoco-warp 4.0.1`、`warp-lang 1.17.0`
- **并行与更新节奏**：`4096` 并行 24 刚体 / 69 DoF SMPL 环境，`120 Hz` 物理步长 / `30 Hz` 控制步长（`decimation=4`），每轮采集 `1` 步（`4,096` env steps/iter），总训练步数 `70,000 iters`（约 `286.7 M` 真实仿真步），每 `10,000` 轮保存 EMA 快照并保留 `actor_ema_best.pt`。
- **公共世界模型与 Goal 表示**：
  - `goal_mode = maxcoord_3d`（2880 维未来 8 帧 `[0, 1, 2, 4, 7, 12, 18, 25]` 3D 刚体目标）
  - `include_rel_pos = True`、`actor_obs = rep_state`（364 维）、`history_length = 1`
  - `Dynamics`: `[2048, 2048, 2048]`，`Critic`: `[512, 256]`，8 步 WM 监督 + 32 步想象 BPTT
  - `ema_decay = 0.996`、`spike_abs_thresh = 25.0`、`spike_rel_thresh = 15.0`
- **公共门控课程超参（`TrackerCurriculumController`）**：
  - `warmup_end_frac = 0.14`、`tighten_end_frac = 0.78`、`max_progress_rate_per_ksteps = 0.035`
  - 噪声：`0.10 -> 0.012`；`action_rate`: `0.10 -> 0.02`
  - 位置核：`pos_sharp 100.0 -> 400.0`、`pos_wide 10.0 -> 50.0`、`pos_anchor_weight 0.05 -> 0.0`
  - 旋转核：`rot_sharp 10.0 -> 26.0`、`rot_wide 1.0 -> 2.8`
  - 学习率：`actor_lr 2e-4 -> 3e-5 -> 1e-5`、`wm_lr 2e-4 -> 4e-5 -> 1.5e-5`、`critic_lr 2e-4 -> 6e-5 -> 3e-5`
- **对比 Actor 架构**：
  - **`custom_res_mlp`**（`scripts/custom_actor_example.py`）：连续残差 MLP，`hidden_dim=1024, num_blocks=4`，无瓶颈，中间二维残差矩阵路由 `CapturableMuon`。
  - **`fsq_ae (64×9)`**（内置默认）：`Encoder[2048, 1024, 512, 256] -> FSQ(64×9) -> Decoder[256, 512, 1024, 2048]`，`latent_bc_weight=0.1`。

### 2. 两组物理与求解器配置差异（对齐前 vs ProtoMotions 对齐）

| 参数项 | 实验 1 & 2（对齐前基线） | 实验 3 & 4（ProtoMotions 对齐） | 对齐说明 |
| :--- | :---: | :---: | :--- |
| `integrator / solver / cone` | `implicitfast / newton / pyramidal` | `implicitfast / newton / pyramidal` | 与 ProtoMotions Newton 保持一致 |
| `timestep / decimation` | `1/120 s` / `4`（30 Hz） | `1/120 s` / `4`（30 Hz） | 与 AMASS 打包帧率一致 |
| `impratio` | `1.0`（默认） | **`10.0`** | 提升法向/切向接触约束精度 |
| `ccd_iterations` | `50`（默认） | **`500`** | 提升连续碰撞检测迭代上限 |
| `nconmax / njmax` | `256 / 512` | **`300 / 512`** | 放宽接触缓冲区避免约束截断 |
| `geom.margin / geom.gap` | `0.001 / 0.0`（XML 默认） | **`0.01 / 0.01`** | 与 ProtoMotions 接触容差一致 |
| `QuietSimulationCfg` | 开启（静默迭代溢出警告） | **移除（暴露真实求解器状态）** | `4096` env 实测 0 溢出警告 |
| 阻尼配置 (`viscous_damping`) | `damping=0, viscous_damping=kd` | `damping=0, viscous_damping=kd` | 规避 `mujoco-warp 4.0.1` 饱和清零导数导致的第 1 步 `NaN` |
| 关节限位 / 自碰撞 | `±180°` / 禁用自碰撞 | `±180°` / 禁用自碰撞 | 适配 Z-up 三铰链欧拉角与 PHC 惯例 |

### 3. AMASS-138 闭环评测协议（`scripts/eval.py`）
在真实 `MuJoCo-Warp` 闭环中对未见测试集 `data/amass_smpl/mjlab_test`（**138 条动作**）从头到尾无重置跟踪：
- **PHC Success (%)**：整条动作全程任意时刻 24 刚体世界系三维位置最大偏差 $\le 0.5\text{ m}$ 且完整跑完。
- **Anchor Success (%)**：根水平偏差 $< 1.0\text{ m}$、高度偏差 $< 0.25\text{ m}$、重力投影偏角 $\arccos < 0.8$。
- **G-MPJPE / L-MPJPE / Root XY (mm)**：全动作世界系平均位置误差 / 扣除骨盆平移旋转后的局部姿态误差 / 骨盆水平漂移。

---

## 二、四组 70k 实验总览对比

| 编号 | 实验名称 (`run_name`) | Actor 架构 | 物理配置 | 状态 | 稳态吞吐 (SPS) | 墙钟总耗时 | PHC Peak / Final (%) | Final `G-MPJPE` (all/succ, mm) | Final `L-MPJPE` (all/succ, mm) | Final `Root XY` (mm) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `long-custom-resmlp-3dgoal-70k` | `custom_res_mlp` | 对齐前基线 | **已完成** | `25,437` | `03:14:10` | `95.65%` (`best`) / `94.20%` (`70k`) | **`43.1 / 40.0`** | **`28.9 / 27.1`** | **`24.8`** |
| **2** | `long-fsq64x9-3dgoal-70k` | `fsq_ae (64×9)` | 对齐前基线 | **已完成** | `25,492` | `03:08:17` | **`99.28%`** (`40k`) / **`97.10%`** (`70k`) | `50.6 / 48.9` | `38.7 / 37.4` | `26.5` |
| **3** | `long-custom-resmlp-3dgoal-proto-70k` | `custom_res_mlp` | ProtoMotions 对齐 | **已完成** | `24,641` | `03:15:01` | `95.65%` (`40k`) / `92.75%` (`70k`) | `43.8 / 38.4` | `30.2 / 26.6` | `24.1` |
| **4** | `long-fsq64x9-3dgoal-proto-70k` | `fsq_ae (64×9)` | ProtoMotions 对齐 | **已完成** | `24,588` | `03:15:07` | `98.55%` (`60k`) / `95.65%` (`70k`) | `48.5 / 45.4` | `36.3 / 33.9` | `24.4` |

---

## 三、各组实验详细记录

### 实验 1：`long-custom-resmlp-3dgoal-70k`（对齐前基线 + `custom_res_mlp`）
- **产物目录**：`results/runs/long-custom-resmlp-3dgoal-70k/2026-11-30_22-03-56`
- **评测文件**：`results/bench/eval_long_resmlp_3dgoal_70k.json`
- **训练日志**：`results/bench/long-custom-resmlp-3dgoal-70k.log`（总墙钟 `03:14:10`，稳态中位吞吐 `25,437 steps/s`，70k 全程 `spike_skipped` 触发仅 `2` 次）
- **启动命令**：
  ```bash
  CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline MUJOCO_GL=egl .venv/bin/python scripts/train.py \
    --actor-plugin scripts/custom_actor_example.py --actor-type custom_res_mlp \
    --actor.hidden-dim 1024 --actor.num-blocks 4 \
    --runner.run-name long-custom-resmlp-3dgoal-70k \
    --runner.max-iterations 70000 --runner.save-interval 5000 --runner.snapshot-interval 10000 \
    --runner.goal-mode maxcoord_3d --runner.ema-decay 0.996 --runner.critic-hidden-dims "(512, 256)" \
    --runner.curriculum.enabled True --runner.curriculum.warmup-end-frac 0.14 --runner.curriculum.tighten-end-frac 0.78 \
    --runner.curriculum.max-progress-rate-per-ksteps 0.035 --runner.curriculum.noise-init 0.10 --runner.curriculum.noise-final 0.012 \
    --runner.curriculum.pos-sharp-init 100.0 --runner.curriculum.pos-sharp-final 400.0 \
    --runner.curriculum.pos-wide-init 10.0 --runner.curriculum.pos-wide-final 50.0 \
    --runner.curriculum.rot-sharp-init 10.0 --runner.curriculum.rot-sharp-final 26.0 \
    --runner.curriculum.rot-wide-init 1.0 --runner.curriculum.rot-wide-final 2.8 \
    --runner.curriculum.actor-lr-mid 3e-5 --runner.curriculum.actor-lr-final 1e-5 \
    --runner.curriculum.wm-lr-init 2e-4 --runner.curriculum.wm-lr-mid 4e-5 --runner.curriculum.wm-lr-final 1.5e-5
  ```
- **训练期关键指标演进**：

  | 步数 | 墙钟耗时 | `Curriculum/progress` | `Curriculum/pos_sharp` | `Loss/state` | `Policy/reward` | `Mean ep_len` | `error_body_pos (m)` |
  | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `10k` | `00:27:35` | `0.0000` | `100.0` | `0.0096` | `2.7001` | `251.75` | `0.1128` |
  | `20k` | `00:55:15` | `0.0000` | `100.0` | `0.0087` | `2.7142` | `271.47` | `0.0862` |
  | `30k` | `01:26:00` | `0.3154` | `167.8` | `0.0065` | `2.6946` | `237.84` | `0.1273` |
  | `40k` | `01:53:30` | `0.6646` | `324.2` | `0.0045` | `2.6827` | `255.12` | `0.1049` |
  | `50k` | `02:20:23` | `0.9742` | `399.5` | `0.0040` | `2.8041` | `298.59` | `0.0314` |
  | `60k` | `02:47:24` | `1.0000` | `400.0` | `0.0035` | `2.8143` | `300.00` | `0.0308` |
  | `70k` | `03:14:10` | `1.0000` | `400.0` | `0.0034` | `2.8242` | `300.00` | `0.0266` |

- **AMASS-138 闭环评测曲线**：

  | Checkpoint | PHC Success (%) | Anchor Success (%) | G-MPJPE (all / succ, mm) | L-MPJPE (all / succ, mm) | Root XY (all / succ, mm) | Reanchor MPJPE (mm) |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
  | `10k` (`actor_ema_010k.pt`) | `94.20%` (130/138) | `97.83%` | `68.0 / 63.5` | `47.7 / 44.3` | `36.4 / 34.6` | `60.9` |
  | `20k` (`actor_ema_020k.pt`) | `92.75%` (128/138) | `96.38%` | `61.2 / 56.0` | `42.1 / 39.2` | `33.8 / 31.1` | `55.3` |
  | `30k` (`actor_ema_030k.pt`) | `92.75%` (128/138) | `97.83%` | `56.5 / 50.6` | `38.2 / 34.9` | `31.6 / 28.4` | `51.4` |
  | `40k` (`actor_ema_040k.pt`) | `94.20%` (130/138) | `98.55%` | `47.2 / 43.6` | `31.8 / 29.6` | `27.5 / 25.5` | `42.7` |
  | `50k` (`actor_ema_050k.pt`) | `94.93%` (131/138) | `97.83%` | `43.8 / 41.2` | `29.2 / 27.8` | `25.4 / 23.9` | `39.4` |
  | `60k` (`actor_ema_060k.pt`) | `94.20%` (130/138) | `97.10%` | `43.4 / 39.9` | `29.3 / 27.2` | `25.2 / 23.2` | `39.1` |
  | **`70k` (`actor_ema.pt`)** | `94.20%` (130/138) | `97.10%` | **`43.1 / 40.0`** | **`28.9 / 27.1`** | **`24.8 / 23.0`** | **`38.8`** |
  | **`best` (`actor_ema_best.pt`)** | **`95.65%` (132/138)** | `97.10%` | `43.7 / 41.3` | `29.6 / 28.1` | `25.2 / 24.0` | `39.2` |

---

### 实验 2：`long-fsq64x9-3dgoal-70k`（对齐前基线 + `fsq_ae 64×9`）
- **产物目录**：`results/runs/long-fsq64x9-3dgoal-70k/2026-12-01_01-22-24`
- **评测文件**：`results/bench/eval_long_fsq64x9_3dgoal_70k.json`
- **训练日志**：`results/bench/long-fsq64x9-3dgoal-70k.log`（总墙钟 `03:08:17`，稳态中位吞吐 `25,492 steps/s`，70k 全程 `spike_skipped` 触发仅 `1` 次）
- **启动命令**：
  ```bash
  CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline MUJOCO_GL=egl .venv/bin/python scripts/train.py \
    --actor-type fsq_ae --actor.bottleneck fsq --actor.latent-dim 64 --actor.num-fsq-levels 9 \
    --runner.run-name long-fsq64x9-3dgoal-70k \
    --runner.max-iterations 70000 --runner.save-interval 5000 --runner.snapshot-interval 10000 \
    --runner.goal-mode maxcoord_3d --runner.ema-decay 0.996 --runner.critic-hidden-dims "(512, 256)" \
    --runner.curriculum.enabled True --runner.curriculum.warmup-end-frac 0.14 --runner.curriculum.tighten-end-frac 0.78 \
    --runner.curriculum.max-progress-rate-per-ksteps 0.035 --runner.curriculum.noise-init 0.10 --runner.curriculum.noise-final 0.012 \
    --runner.curriculum.pos-sharp-init 100.0 --runner.curriculum.pos-sharp-final 400.0 \
    --runner.curriculum.pos-wide-init 10.0 --runner.curriculum.pos-wide-final 50.0 \
    --runner.curriculum.rot-sharp-init 10.0 --runner.curriculum.rot-sharp-final 26.0 \
    --runner.curriculum.rot-wide-init 1.0 --runner.curriculum.rot-wide-final 2.8 \
    --runner.curriculum.actor-lr-mid 3e-5 --runner.curriculum.actor-lr-final 1e-5 \
    --runner.curriculum.wm-lr-init 2e-4 --runner.curriculum.wm-lr-mid 4e-5 --runner.curriculum.wm-lr-final 1.5e-5
  ```
- **训练期关键指标演进**：

  | 步数 | 墙钟耗时 | `FSQ/perplexity` (训练 4096 env) | `Curriculum/progress` | `Loss/state` | `Policy/reward` | `Mean ep_len` | `error_body_pos (m)` |
  | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `10k` | `00:27:33` | `8.139` | `0.0000` | `0.0100` | `2.4976` | `248.29` | `0.1089` |
  | `20k` | `00:54:22` | `8.255` | `0.0000` | `0.0081` | `2.6366` | `258.56` | `0.1094` |
  | `30k` | `01:21:13` | `8.378` | `0.3178` | `0.0071` | `2.5818` | `229.31` | `0.1464` |
  | `40k` | `01:48:04` | `8.438` | `0.6678` | `0.0048` | `2.5421` | `218.97` | `0.1713` |
  | `50k` | `02:14:43` | `8.362` | `0.9742` | `0.0042` | `2.6492` | `222.20` | `0.1451` |
  | `60k` | `02:41:30` | `8.385` | `1.0000` | `0.0038` | `2.6538` | `212.36` | `0.1486` |
  | `70k` | `03:08:17` | **`8.404`** | `1.0000` | `0.0034` | `2.6558` | `239.74` | `0.1305` |

- **AMASS-138 闭环评测曲线**：
  > 注：该组 `eval.py` 当时使用 `num_envs=46` 且未过滤已结束停滞帧，因此 JSON 中 `FSQ/perplexity` 报告为 `6.29 ~ 6.45`；在 AMASS-138 全部 **30,834 个活跃帧**合并重算后，`70k` 模型真实测试集困惑度为 **`7.58 / 9.0`**（此后在实验 3/4 评测前已修复 `amass_eval.py` 为活跃帧合并统计）。

  | Checkpoint | PHC Success (%) | Anchor Success (%) | G-MPJPE (all / succ, mm) | L-MPJPE (all / succ, mm) | Root XY (all / succ, mm) | Reanchor MPJPE (mm) | Eval Perplexity (旧口径) |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `10k` (`actor_ema_010k.pt`) | `97.83%` (135/138) | `99.28%` | `79.9 / 77.6` | `61.9 / 60.3` | `38.7 / 37.4` | `73.9` | `6.285` |
  | `20k` (`actor_ema_020k.pt`) | `96.38%` (133/138) | `98.55%` | `67.5 / 64.0` | `52.0 / 49.4` | `33.7 / 32.2` | `64.9` | `6.352` |
  | `30k` (`actor_ema_030k.pt`) | `97.83%` (135/138) | **`100.0%`** | `61.0 / 59.6` | `46.9 / 45.8` | `30.9 / 30.5` | `59.5` | `6.403` |
  | **`40k` (`actor_ema_040k.pt`)** | **`99.28%` (137/138)** | **`100.0%`** | `54.5 / 53.8` | `41.6 / 41.1` | `27.8 / 27.5` | `53.2` | `6.433` |
  | `50k` (`actor_ema_050k.pt`) | `95.65%` (132/138) | `99.28%` | `50.2 / 47.2` | `38.6 / 36.3` | `26.6 / 25.0` | `49.2` | `6.434` |
  | `60k` (`actor_ema_060k.pt`) | `95.65%` (132/138) | `98.55%` | **`49.9 / 47.3`** | **`38.0 / 36.2`** | **`26.2 / 24.6`** | **`48.6`** | `6.454` |
  | `70k` (`actor_ema.pt`) | `97.10%` (134/138) | `99.28%` | `50.6 / 48.9` | `38.7 / 37.4` | `26.5 / 25.6` | `49.0` | `6.449`（真值 `7.58`） |
  | `best` (`actor_ema_best.pt`) | `96.38%` (133/138) | `98.55%` | `50.4 / 48.3` | `38.5 / 36.8` | `26.7 / 25.5` | `49.0` | `6.441` |

---

### 实验 3：`long-custom-resmlp-3dgoal-proto-70k`（ProtoMotions 对齐物理 + `custom_res_mlp`）
- **状态**：已完成
- **预期产物**：`results/runs/long-custom-resmlp-3dgoal-proto-70k/`、`results/bench/eval_long_resmlp_proto_70k.json`
- **物理变更**：`impratio=10.0`、`ccd_iterations=500`、`nconmax=300`、`njmax=512`、`geom.margin=0.01`、`geom.gap=0.01`，移除 `QuietSimulationCfg`
- **启动命令**：
  ```bash
  CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline MUJOCO_GL=egl .venv/bin/python scripts/train.py \
    --actor-plugin scripts/custom_actor_example.py --actor-type custom_res_mlp \
    --actor.hidden-dim 1024 --actor.num-blocks 4 \
    --runner.run-name long-custom-resmlp-3dgoal-proto-70k \
    --runner.max-iterations 70000 --runner.save-interval 5000 --runner.snapshot-interval 10000 \
    --runner.goal-mode maxcoord_3d --runner.ema-decay 0.996 --runner.critic-hidden-dims "(512, 256)" \
    --runner.curriculum.enabled True --runner.curriculum.warmup-end-frac 0.14 --runner.curriculum.tighten-end-frac 0.78 \
    --runner.curriculum.max-progress-rate-per-ksteps 0.035 --runner.curriculum.noise-init 0.10 --runner.curriculum.noise-final 0.012 \
    --runner.curriculum.pos-sharp-init 100.0 --runner.curriculum.pos-sharp-final 400.0 \
    --runner.curriculum.pos-wide-init 10.0 --runner.curriculum.pos-wide-final 50.0 \
    --runner.curriculum.rot-sharp-init 10.0 --runner.curriculum.rot-sharp-final 26.0 \
    --runner.curriculum.rot-wide-init 1.0 --runner.curriculum.rot-wide-final 2.8 \
    --runner.curriculum.actor-lr-mid 3e-5 --runner.curriculum.actor-lr-final 1e-5 \
    --runner.curriculum.wm-lr-init 2e-4 --runner.curriculum.wm-lr-mid 4e-5 --runner.curriculum.wm-lr-final 1.5e-5
  ```
- **训练与评测数据**：`<!-- AUTO_EXP3_START -->
- **实测吞吐与稳定性**：稳态中位吞吐 `24,641 steps/s`，总墙钟 `03:15:01`，70k 全程 `spike_skipped` 触发 `5` 次。
- **训练期关键指标演进**：

  | 步数 | 墙钟耗时 | `Curriculum/progress` | `Curriculum/pos_sharp` | `Loss/state` | `Policy/reward` | `Mean ep_len` | `error_body_pos (m)` |
  | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `10k` | `00:28:20` | `0.0000` | `100.0000` | `0.0108` | `2.6103` | `272.77` | `0.1066` |
  | `20k` | `00:56:06` | `0.0000` | `100.0000` | `0.0098` | `2.6504` | `270.25` | `0.1114` |
  | `30k` | `01:23:52` | `0.2530` | `144.9551` | `0.0082` | `2.5638` | `255.35` | `0.1508` |
  | `40k` | `01:51:50` | `0.5500` | `273.4652` | `0.0061` | `2.5728` | `228.78` | `0.1674` |
  | `50k` | `02:19:30` | `0.8779` | `389.1080` | `0.0052` | `2.6917` | `261.54` | `0.0982` |
  | `60k` | `02:47:13` | `1.0000` | `400.0000` | `0.0050` | `2.7658` | `298.52` | `0.0434` |
  | `70k` | `03:15:01` | `1.0000` | `400.0000` | `0.0045` | `2.7674` | `297.74` | `0.0385` |

- **AMASS-138 闭环评测曲线**：

  | Checkpoint | PHC Success (%) | Anchor Success (%) | G-MPJPE (all / succ, mm) | L-MPJPE (all / succ, mm) | Root XY (all / succ, mm) | Reanchor MPJPE (mm) |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
  | `10k` (`actor_ema_010k.pt`) | `93.48%` (129/138) | `100.00%` | `64.1 / 59.9` | `45.0 / 42.0` | `35.7 / 34.0` | `58.7` |
  | `20k` (`actor_ema_020k.pt`) | `92.03%` (127/138) | `97.83%` | `59.4 / 53.7` | `41.6 / 37.9` | `32.8 / 30.3` | `54.2` |
  | `30k` (`actor_ema_030k.pt`) | `94.93%` (131/138) | `97.83%` | `55.1 / 51.8` | `37.7 / 35.6` | `31.0 / 29.4` | `50.3` |
  | `40k` (`actor_ema_040k.pt`) | `95.65%` (132/138) | `97.10%` | `49.0 / 45.2` | `33.4 / 31.2` | `27.2 / 25.5` | `44.6` |
  | `50k` (`actor_ema_050k.pt`) | `93.48%` (129/138) | `97.83%` | `45.1 / 40.4` | `31.0 / 28.0` | `24.9 / 22.5` | `41.0` |
  | `60k` (`actor_ema_060k.pt`) | `94.93%` (131/138) | `97.10%` | `45.0 / 41.5` | `31.3 / 29.0` | `24.7 / 23.2` | `41.0` |
  | `70k` (`actor_ema.pt`) | `92.75%` (128/138) | `97.83%` | `43.8 / 38.4` | `30.2 / 26.6` | `24.1 / 21.4` | `39.8` |
  | `best` (`actor_ema_best.pt`) | `94.20%` (130/138) | `97.83%` | `44.5 / 40.1` | `30.6 / 27.7` | `24.4 / 22.4` | `40.3` |
<!-- AUTO_EXP3_END -->`

---

### 实验 4：`long-fsq64x9-3dgoal-proto-70k`（ProtoMotions 对齐物理 + `fsq_ae 64×9`）
- **状态**：已完成
- **预期产物**：`results/runs/long-fsq64x9-3dgoal-proto-70k/`、`results/bench/eval_long_fsq64x9_proto_70k.json`
- **物理变更**：与实验 3 完全一致（`impratio=10.0`、`ccd_iterations=500`、`nconmax=300`、`njmax=512`、`geom.margin=0.01`、`geom.gap=0.01`，移除 `QuietSimulationCfg`）
- **启动命令**：
  ```bash
  CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline MUJOCO_GL=egl .venv/bin/python scripts/train.py \
    --actor-type fsq_ae --actor.bottleneck fsq --actor.latent-dim 64 --actor.num-fsq-levels 9 \
    --runner.run-name long-fsq64x9-3dgoal-proto-70k \
    --runner.max-iterations 70000 --runner.save-interval 5000 --runner.snapshot-interval 10000 \
    --runner.goal-mode maxcoord_3d --runner.ema-decay 0.996 --runner.critic-hidden-dims "(512, 256)" \
    --runner.curriculum.enabled True --runner.curriculum.warmup-end-frac 0.14 --runner.curriculum.tighten-end-frac 0.78 \
    --runner.curriculum.max-progress-rate-per-ksteps 0.035 --runner.curriculum.noise-init 0.10 --runner.curriculum.noise-final 0.012 \
    --runner.curriculum.pos-sharp-init 100.0 --runner.curriculum.pos-sharp-final 400.0 \
    --runner.curriculum.pos-wide-init 10.0 --runner.curriculum.pos-wide-final 50.0 \
    --runner.curriculum.rot-sharp-init 10.0 --runner.curriculum.rot-sharp-final 26.0 \
    --runner.curriculum.rot-wide-init 1.0 --runner.curriculum.rot-wide-final 2.8 \
    --runner.curriculum.actor-lr-mid 3e-5 --runner.curriculum.actor-lr-final 1e-5 \
    --runner.curriculum.wm-lr-init 2e-4 --runner.curriculum.wm-lr-mid 4e-5 --runner.curriculum.wm-lr-final 1.5e-5
  ```
- **训练与评测数据**：`<!-- AUTO_EXP4_START -->
- **实测吞吐与稳定性**：稳态中位吞吐 `24,588 steps/s`，总墙钟 `03:15:07`，70k 全程 `spike_skipped` 触发 `1` 次。
- **训练期关键指标演进**：

  | 步数 | 墙钟耗时 | `FSQ/perplexity` (训练 4096 env) | `Curriculum/progress` | `Loss/state` | `Policy/reward` | `Mean ep_len` | `error_body_pos (m)` |
  | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `10k` | `00:28:27` | `8.2096` | `0.0000` | `0.0120` | `2.4646` | `265.19` | `0.0976` |
  | `20k` | `00:56:13` | `8.3091` | `0.0000` | `0.0100` | `2.6082` | `248.52` | `0.1184` |
  | `30k` | `01:24:06` | `8.3877` | `0.0879` | `0.0092` | `2.6191` | `267.30` | `0.1034` |
  | `40k` | `01:51:55` | `8.4841` | `0.4379` | `0.0076` | `2.5393` | `246.41` | `0.1243` |
  | `50k` | `02:19:42` | `8.4781` | `0.7012` | `0.0052` | `2.5638` | `241.79` | `0.1415` |
  | `60k` | `02:47:26` | `8.4389` | `1.0000` | `0.0053` | `2.6330` | `256.97` | `0.0868` |
  | `70k` | `03:15:07` | `8.4171` | `1.0000` | `0.0043` | `2.6475` | `252.59` | `0.1553` |

- **AMASS-138 闭环评测曲线**：

  | Checkpoint | PHC Success (%) | Anchor Success (%) | G-MPJPE (all / succ, mm) | L-MPJPE (all / succ, mm) | Root XY (all / succ, mm) | Reanchor MPJPE (mm) | Eval Perplexity (活跃帧合并) |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `10k` (`actor_ema_010k.pt`) | `94.20%` (130/138) | `99.28%` | `80.0 / 72.7` | `61.3 / 56.2` | `40.6 / 36.5` | `76.6` | `7.313` |
  | `20k` (`actor_ema_020k.pt`) | `97.83%` (135/138) | `99.28%` | `65.9 / 63.7` | `51.6 / 49.7` | `33.3 / 32.4` | `66.1` | `7.369` |
  | `30k` (`actor_ema_030k.pt`) | `97.83%` (135/138) | `99.28%` | `62.5 / 60.8` | `48.4 / 47.2` | `31.1 / 30.4` | `60.9` | `7.411` |
  | `40k` (`actor_ema_040k.pt`) | `96.38%` (133/138) | `97.10%` | `56.9 / 53.6` | `42.9 / 40.5` | `28.1 / 26.9` | `54.7` | `7.443` |
  | `50k` (`actor_ema_050k.pt`) | `97.83%` (135/138) | `100.00%` | `53.7 / 51.5` | `40.3 / 38.6` | `26.5 / 25.5` | `52.0` | `7.482` |
  | `60k` (`actor_ema_060k.pt`) | `98.55%` (136/138) | `100.00%` | `49.9 / 48.5` | `37.7 / 36.5` | `24.8 / 24.0` | `48.4` | `7.497` |
  | `70k` (`actor_ema.pt`) | `95.65%` (132/138) | `99.28%` | `48.5 / 45.4` | `36.3 / 33.9` | `24.4 / 23.0` | `47.4` | `7.497` |
  | `best` (`actor_ema_best.pt`) | `96.38%` (133/138) | `99.28%` | `48.5 / 45.9` | `36.4 / 34.3` | `24.3 / 23.1` | `47.5` | `7.497` |
<!-- AUTO_EXP4_END -->`

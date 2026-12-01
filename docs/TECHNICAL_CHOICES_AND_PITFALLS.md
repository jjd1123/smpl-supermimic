# SMPL-SuperMimic 技术选型与实战避坑指南

本文档系统总结了 `smpl_mimic` 在 **AMASS 全量数据集（11,313 条动作）** 上使用 **SuperMimic 可微世界模型** 高速训练 **24 刚体 / 69 自由度 SMPL 全身动作跟踪器（Tracker）** 的核心技术决策，以及从零搭建到收敛至 `99.28%` 成功率 / `<50 mm` Global MPJPE 过程中踩过的关键工程与算法坑。

---

## 一、核心技术选型（Technical Choices）

### 1. 为什么用「MaxCoord + 可微世界模型 BPTT」替代纯无模型 PPO？
- **样本效率与训练速度量级提升**：在 24 刚体、69 DoF 的 SMPL 人体上，传统无模型 PPO / AMP（如 PHC）需要数亿至数十亿步仿真交互才能覆盖 11,313 条 AMASS 动作；而 SuperMimic 通过 **8 步真实轨迹监督拟合前向动力学 `Dynamics`**，再在冻结的世界模型中执行 **32 步可微想象展开（Imagined Rollout）+ GAE Value Bootstrap + BPTT**，直接利用奖励对动作的解析梯度更新策略。单张 H200 上总吞吐超过 **30,000 steps/s**，**10 分钟内即可突破 90% 测试集成功率，约 4.5 小时完成 100k 轮训练达到 >98.5% 成功率**。
- **MaxCoord（极大坐标表征）抑制长链误差累积**：广义坐标（GenCoord，关节角）下，骨盆或髋关节 `1°~2°` 的预测偏差会沿运动学链放大为足端/手端数十厘米的位置误差。采用全身 24 刚体世界系位姿与速度（`312` 维）转换到根系局部表征（`rep_state`, `364` 维），让世界模型和奖励函数直接在刚体笛卡尔/旋转空间对齐。

### 2. SMPL 物理资产与稳定 PD 执行器设计（`sim/smpl_robot.py`）
- **控制频率与 ProtoMotions 求解器参数对齐**：物理仿真步长设为 `1/120 s`（120Hz，`integrator="implicitfast"`、`solver="newton"`、`cone="pyramidal"`、`impratio=10.0`、`iterations=100`、`ls_iterations=50`、`ccd_iterations=500`、`nconmax=300`、`njmax=512`），所有几何体设置 `margin = 0.01, gap = 0.01`，不使用静默屏蔽溢出警告的 `QuietSimulationCfg`；`decimation = 4`，策略控制频率严格对齐 AMASS 打包帧率 **30Hz（`dt = 1/30 s`）**。
- **`viscous_damping` 抗饱和 NaN**：SMPL 关节力矩上限设为 `500 N·m`。在 **`mujoco-warp 4.0.1` / 上游 MuJoCo（`c4137ef7c`）** 中，只要执行器 `forcerange` 或关节 `jnt_actfrcrange` 发生饱和截断，`implicitfast` 积分器会强制将执行器阻尼的速度导数置 `0`；SMPL 轻肢体（`armature=0.02`）+ 高刚度（`kd=30~100`）一旦触顶失去隐式阻尼，120Hz 下会**在第 1 步直接炸成 `NaN`**。我们将执行器 `damping` 置 `0`，把全部阻尼写入关节的 **`viscous_damping`**（`dof_damping`），使 MuJoCo `implicitfast` 始终将 $M + \Delta t \cdot D$ 隐式并入质量矩阵，在力矩饱和时零发散。
- **保留 `±180°` 三铰链限位并消除双重刚度与自碰撞干扰**：加载 `smpl_humanoid.xml` 后清空 XML 内置关节刚度/阻尼（由 `BuiltinPositionActuatorCfg` 接管），保留三铰链欧拉角 `[-180°, 180°]` 范围（不可照搬 PHC Y-up 球关节的窄限位，否则约 20% AMASS 正常动作会被错误截断），并将全部刚体 `conaffinity` 置 `0`、排除相邻刚体碰撞，仅保留与地面的接触检测。

### 3. 参考目标空间：`joint_window (1470-D)` vs `maxcoord_3d (2880-D)`
`SMPLMaxCoordRepresentation` 同时支持两种目标表示：
- **`joint_window`（默认，1470 维）**：读取未来窗口的关节角目标 + 锚点相对位姿，启动零预计算开销，适合快速验证。但关节欧拉角与世界系刚体奖励之间隔着非线性正向运动学，全量收敛后 Global MPJPE 平台期约在 `53~57 mm`。
- **`maxcoord_3d`（高精度推荐，2880 维）**：选取未来 8 个非均匀前瞻帧 `(0, 1, 2, 4, 7, 12, 18, 25)`（覆盖当前帧到未来 `0.83 s`），直接提取 24 个刚体相对于当前机器人根系的 **3D 位置(3) + 6D 旋转(6) + 线速度(3) + 角速度(3)**（`8 × 24 × 15 = 2880` 维）。输入目标与输出奖励同处 3D 刚体空间，消除了 FK 映射瓶颈，将 Global MPJPE 直接压低至 **`48.7 ~ 49.7 mm`**（Local MPJPE **`36.4 ~ 36.8 mm`**）。
- **显存折中设计**：为避免在 BPTT 中重复跑全量 FK，`maxcoord_3d` 在绑定环境时按 `65,536` 帧分块预计算刚体状态驻留显存：位置与四元数存 `float32` 保证几何精度，线速度与角速度存 **`float16`**，在不损失跟踪精度的前提下节省约 40% 显存。

### 4. 可插拔 Actor 协议与 GPC 风格 `FSQ` 瓶颈（`actors/`）
- **`FSQ (64×9)` 离散技能瓶颈**：采用 Mentzer et al. / GPC 风格的 `FiniteScalarQuantizer`（`tanh` 有界缩放 + STE 四舍五入到奇整数水平 `{-4..+4}`）。相比 VQ-VAE，FSQ 无需额外的 commitment loss 或 codebook EMA 维护，训练全程零塌缩（单标量困惑度稳定在 `7.4 ~ 7.7 / 9.0`）；潜空间从 `40×9` 扩至 `64×9` 后基本消除了离散瓶颈相对于连续策略的精度折损。
- **`BaseTrackerActor` 解耦协议**：将策略与引擎的交互收敛为 `forward(obs_td)`、`update_normalization(obs_td)`、`auxiliary_loss()`、`diagnostics(obs_td)` 和 `muon_parameters()` 五个标准接口，Runner 与评测器中零 `isinstance` 硬编码，外部脚本可通过 `@register_actor` + `--actor-plugin` 零侵入接入任意自定义网络。

### 5. 世界系多尺度 PHC 奖励与终止同步（`wm/rewards.py`）
- **多尺度指数核解决「远距无梯度、近距无精度」矛盾**：
  - 位置项（总权 `0.5`）：拆为尖锐核 `0.25 * exp(-pos_sharp * d_pos)`（抓毫米级对齐）、中程核 `(0.25 - w_anc) * exp(-pos_wide * d_pos)` 与远距锚定核 `w_anc * exp(-4 * d_pos)`（大偏差时仍提供平滑拉回梯度）。
  - 旋转项（总权 `0.3`）：拆为 `0.15 * exp(-rot_sharp * d_rot) + 0.15 * exp(-rot_wide * d_rot)`。
- **真实仿真与世界模型软终止严格对齐**：在 `smpl_env.py` 与 `SMPLWorldModelEnv` 中同步加入 `anchor_pos_3d (0.8 m)` 3D 根偏离终止，避免策略在世界模型想象中学会“原地踏步混局部姿态分”。

### 6. `CapturableMuon + Adam` 混合优化器与在线难例采样
- **分层优化器路由**：MLP / 残差块内部的 2D 隐藏层权重矩阵交给 Newton-Schulz 正交化的 **`CapturableMuon`**（加速深层特征变换收敛），而维度不对称的输入投影层、69 维动作输出头、LayerNorm 及偏置交给 **Fused Capturable `Adam`**。
- **`ReturnSampler` 自适应重置**：在线统计 AMASS 时间轴各分桶的实际折扣回报，将重置概率动态集中在低回报难片段（如空翻、街舞、快速转身），同时保留 `explore` 均匀采样防止遗忘简单步行动作。

---

## 二、实战踩坑与解决方案清单（Pitfalls & Fixes）

### 坑 1：SMPL 在 MuJoCo-Warp 4.0.1 中显式 PD / `forcerange` / `jnt_actfrcrange` 饱和瞬间 `NaN` 爆炸
- **现象**：将 PHC（IsaacGym / PhysX）的 SMPL 高刚度高阻尼参数（`kp = 300 ~ 1000`、`kd = 30 ~ 100`）搬到 MuJoCo 120Hz（$\Delta t = 1/120\text{ s}$）时，下面 **3 种看似合理的写法都会直接炸成 `NaN`**：
  1. **Python 侧显式 PD**（如 `IdealPdActuatorCfg` 计算 $\tau = \text{clip}(k_p(q_{\text{ref}} - q) - k_d \dot{q}, \pm\tau_{\max})$ 再施加为外力）：**1～2 个物理子步内即炸成 `NaN`**；
  2. **原生 `<position>` 执行器把 `kd` 放在 `damping`（`biasprm[2] = -kd`）并开启 `actuator_forcerange = ±500`**：重度动作或落地力矩触顶时高频振荡并炸成 `NaN`；
  3. **照搬 ProtoMotions 旧版 `jnt_actfrcrange = ±500`（绕开 `actuator_forcerange`）**：在 `mujoco-warp == 4.0.1` 下，**实测第 1 步即 100% 触发 Cholesky / 速度爆炸 `NaN`**（实测 `impratio=10/1`、`ccd=500/50`、`margin=0.01/0.001` 三组消融全部在第 1 步 NaN）。
- **物理与源码根因（为什么 SuperMimic G1 和 ProtoMotions 旧版没爆，而我们在 `mujoco_warp 4.0.1` 会爆？）**：
  1. **G1 增益低 15～30 倍且跑 200Hz**：对比 `mjlab` 中 `g1_constants.py`，Unitree G1 按 $10\text{ Hz}$ 固有频率标定增益（`kp ≈ 14 ~ 99`、`kd ≈ 0.9 ~ 6.3`）配合 `200 Hz` 子步（$\Delta t = 0.005\text{ s}$），稳定数 $\frac{k_d \Delta t}{I_{\text{eff}}} \le 1.25 < 2$，处在舒适稳定区内；而 SMPL 加上 `armature = 0.02` 后 $\frac{k_d \Delta t}{I_{\text{eff}}} \approx 12 \sim 42 \gg 2$，显式 PD 必然指数发散；
  2. **上游 MuJoCo & `mujoco_warp 4.0.1` 补齐了 `jnt_actfrcrange` 饱和导数清零**：
     - `ProtoMotions` 锁定的依赖是旧版 **`mujoco-warp == 3.5.0.2` / `newton == 1.0.0`**，当时只对 `actuator_forcerange` 清零阻尼导数、**漏掉了 `jnt_actfrcrange`**，因此它的 `jnt_actfrcrange` 方案在 3.5.0.2 里还能带着隐式阻尼跑通；
     - 随后上游 `google-deepmind/mujoco`（commit `c4137ef7c` / `aeb871ba1`）和 **`mujoco-warp == 4.0.1`**（`mujoco_warp/_src/derivative.py` 中 `_qderiv_actuator_passive_vel` 的 `_jnt_actfrc_clamped` 与 `_tendon_actfrc_clamped`）正式修掉了这个物理不一致：只要执行器或关节力矩被截断，速度偏导 $\partial \tau / \partial \dot{q}$ 立即强行置 `0.0`（防止非光滑饱和导数破坏 $M - \Delta t \cdot q_{\text{Deriv}}$ 的正定性导致 Cholesky 失败）。一旦轻肢体 SMPL 在落地或强跟踪瞬间触及力矩上限，执行器 `damping = 80 ~ 100` 瞬间归零，120Hz 物理步直接发散成 `NaN`；
  3. **XML 遗留被动弹簧**：原始 `smpl_humanoid.xml` 在 `<joint>` 上写死了 `stiffness="800" damping="80"`（给 IsaacGym 解析参数用），直接进 MuJoCo 会变成拉向 0 位的真实弹簧（双重刚度 + 强行拽回 T-pose），而 G1 的 MJCF 没有这个问题。
- **官方建议与我们的最终解法（`sim/smpl_robot.py` + `sim/smpl_env.py`）**：
  DeepMind 官方 `doc/changelog.rst` 明确指出：饱和执行器不再贡献隐式阻尼后，轻肢体模型要么**大幅减小 `timestep`（如 960Hz，训练慢 8 倍）**、要么**调大 `armature`（失真动力学）**；而 `mjlab` 在 `v1.3.0`（`#1360`）专门提供了 `viscous_damping`（写入关节 `dof_damping`）来与执行器 `damping` 解耦：
  1. 使用 MuJoCo 原生 **`BuiltinPositionActuatorCfg`**，让刚度项进入隐式积分链路；
  2. 加载 MJCF 后将所有非根关节的 XML `joint.stiffness` 和 `joint.damping` 清零，并保留 `(-180°, 180°)` 三铰链范围（不可照搬 PHC Y-up 球关节的 `±5.625°/±60°` 窄限位，实测 AMASS 欧拉角拆解下约 20% 帧会越界）；
  3. 执行器内设 **`damping = 0.0`**，把全部 $k_d$ 写入关节的 **`viscous_damping`**（同时配置 `armature = 0.02`、`effort_limit = 500`）：`derivative.py` 中被动关节粘滞阻尼永远不会被跳过，使 `implicitfast` 始终将 $M + \Delta t \cdot D$ 隐式并入质量矩阵——即便执行器力矩饱和打满，依然 **0 NaN 稳定运行**；
  4. 对齐 ProtoMotions Newton/MuJoCo-Warp 接触参数：`impratio=10.0`、`ccd_iterations=500`、`geom.margin=0.01`、`geom.gap=0.01`、`nconmax=300`、`njmax=512`，并移除 `QuietSimulationCfg` 静默开关以暴露任何真实求解器溢出。

### 坑 2：SMPL 三铰链球关节解析 IK 的「欧拉孪生解跳变」（Euler Twin Flip）
- **现象**：上游 `supermimic` 的 `AnalyticIK` 只支持每段刚体间 1～2 个铰链（适配 G1 机器人）；而 SMPL 除根关节外有 23 个球关节，每个球关节由 **3 个共点正交铰链（X-Y-Z 欧拉角）** 组成。对于同一个相对旋转矩阵 $R$，欧拉分解恒存在一对数学等价的孪生解 $(u_1, u_2, u_3)$ 与 $(u_1+\pi, \pi-u_2, u_3+\pi)$。若直接使用 XML 的 `[-180°, 180°]` 范围选取解，机器人在深蹲、高抬腿或大幅挥臂时，解析 IK 会在相邻两帧之间突然跳到另一支孪生解（关节角瞬变 $\pm 180°$），导致 `joint_limit` 惩罚与差分角速度瞬间爆炸。
- **解法**：在 `wm/analytic_ik.py`（`SMPLAnalyticIK`）中实现 3 铰链链式约化，并为全身 69 个自由度逐一标定**窄于 $180°$ 的解剖学消歧盒 `SMPL_DISAMBIG_DEG`**（例如膝关节 `y ∈ [-50°, 145°], x/z ∈ [-25°, 25°]`），从几何上保证孪生解不可能同时落入合法盒内，彻底锁死连续解剖学分支（单测验证 23 个关节链旋转矩阵重构最大误差 `< 1e-4`）。

### 坑 3：原版根系重锚定奖励导致水平全局漂移（Global MPJPE 高达 ~170 mm）
- **现象**：早期直接沿用 BeyondMimic / SuperMimic 默认的 `tracking_reward` 时，局部姿态看起来很准（Local MPJPE `~41 mm`），但在 PHC 0.5m 世界系评测下成功率只有 **`42% ~ 52%`**，Root XY 漂移超过 `150 mm`。原因是原版奖励每一步都把参考动作重新平移对齐到机器人当前骨盆位置，策略对水平面累积滑移几乎无感。
- **解法**：切换为 `reward_mode = "phc"` 世界系跟踪奖励，且默认开启 **`include_rel_pos = True`**——注意上游 `supermimic` 为迁就无全局定位的真机部署，默认在 Actor 目标中裁掉了 `motion_anchor_pos_b`（只给世界模型看、不给 Actor 看），开启 `include_rel_pos` 后 Actor 才能直接感知并修正自身与世界系参考轨迹的 3D 平移偏差，成功率立刻从 `52%` 跃升至 **`96%+`**。

### 坑 4：CUDA Graph（`CapturedUpdate`）下的隐式指针失效、静默旧学习率与 `sqrt(0)` NaN
- **现象**：为跑出 30,000+ SPS，`WM` 更新与 `Policy` 32 步 BPTT 全程录制在 PyTorch CUDA Graph 中执行，任何违反静态计算图假设的写法都会翻车：
  1. 用普通 Python `float` 更新 `optimizer.param_groups[0]["lr"]`，CUDA Graph 重放时**静默沿用录制那一刻的旧学习率**，余弦退火完全失效；
  2. 上游 `EmpiricalNormalization.update()` 执行 `self._std = torch.sqrt(self._var)` 会分配新 Tensor，导致图内捕获的旧 `_std` 显存地址悬空或数值冻结；
  3. 用 `torch.bincount` 计算 FSQ 码本困惑度或用 `.item()` 做梯度判断，会触发 CPU-GPU 同步直接炸掉图捕获；
  4. 3D 锚点终止距离若写 `(anchor_pos - root_pos).norm(dim=-1)`，当重置帧误差恰好为 `0` 时，`sqrt(0)` 的反向导数为 `Inf/NaN`，直接污染整批 BPTT 梯度。
- **解法**：
  1. 学习率（`wm_lr / actor_lr / critic_lr`）与全部课程奖励系数均定义为 **0 维 GPU Tensor**，调度时通过 `.fill_(val)` 原地改写显存值，无需重录 CUDA Graph；
  2. 统一使用 `CudaGraphNorm`（通过 `.copy_()` 原地更新 `_std`），且严格在 `torch.inference_mode()` 之外批量刷新统计量；
  3. FSQ 困惑度改为纯矩阵比较 `(indices.unsqueeze(-1) == level_ids).float().mean(0)`；
  4. 3D 锚点误差写成 `torch.sqrt(sq_sum + 1e-8)` 保证零点梯度有界。

### 坑 5：32 步 BPTT 梯度尖峰污染动量缓冲 & 全局梯度裁剪压扁 Muon
- **现象**：32 步连续动力学连乘在刚体撞地或跨越软终止阈值时，偶发梯度范数暴涨至 `10² ~ 10⁴`。一旦某一步异常梯度写进 Adam 的二阶矩或 Muon 的 `momentum_buffer`，后续几十步策略输出会剧烈畸变，进而在真实仿真中采回一堆摔倒垃圾数据把世界模型也带崩。同时，若将 Muon 的大二维矩阵与 Adam 的小参数混在一起做全局 `clip_grad_norm_`，大矩阵的范数会把输入/输出头 Adam 梯度压到接近 0。
- **解法**：在 `SMPLActorCriticPolicyLearner` 中实现 **解耦梯度裁剪 + 图内无分支尖峰跳过（Spike Guard）**：
  - 仅对 `_adam_params` 施加 `clip_grad_norm_(max_norm=1.0)` 与 `clip_grad_value_(0.1)`；
  - 维护梯度范数 EMA，当单步全局范数非有限或超过 `max(25.0, 15.0 × ema)` 时，`keep` 掩码置 `False`；
  - 图内无分支执行 `torch.where(keep, new_state, old_state)` 原地保留优化器前的权重、Adam 动量与 `CapturableMuon` 动量缓冲，且跳过该步 `ModelEMA` 更新。

### 坑 6：过早收紧奖励核或盲目按步数退火引发「世界模型钻空子（Model Exploitation）」
- **现象**：若从第 0 步就使用高锐度核（如 `pos_sharp = 450`）和极小噪声（`0.01`），初期误差较大时指数核梯度接近 0，训练极慢；反之若只按固定步数强行推进课程，当世界模型在新状态分布上尚未训准时就收窄探索噪声，Actor 会在 32 步想象里找到世界模型的预测漏洞刷出虚高 `Policy/reward`，而真实仿真 `ep_len` 暴跌、`Loss/state` 剧烈振荡。
- **解法**：设计闭环门控课程控制器 `TrackerCurriculumController`（`engine/curriculum.py`）：
  - **Gate A / Gate B 准入门槛**：只有当世界模型损失 `Loss/state`、真实平均存活长度 `ep_len` 和无偏采样回报 `uniform_ret` 同时达标时，才允许课程进度 $u \in [0, 1]$ 平滑前进；
  - **闭环阻尼回补**：一旦检测到梯度尖峰冷却期或 `Loss/state` 反弹超过历史最低值的 `1.25×`，立即冻结课程推进，并根据振荡幅度自动回补动作探索噪声 `cushion`，为世界模型补齐该区域的真实物理样本。

### 坑 7：`mjlab.TYRO_FLAGS` 导致的 CLI 子命令失效、元组字面量语法与插件类幂等问题
- **现象**：
  1. `mjlab.TYRO_FLAGS` 默认开启了 `tyro.conf.AvoidSubcommands`、`FlagConversionOff` 和 `UsePythonSyntaxForLiteralCollections`：
     - `AvoidSubcommands` 会导致带默认值的 `Union[ActorCfgA, ActorCfgB]` 子命令被静默折叠成默认类，外部自定义 Actor 的超参无法从命令行传入；
     - `FlagConversionOff` 要求布尔开关必须显式传 `True` / `False`（如 `--runner.curriculum.enabled True`）；
     - `UsePythonSyntaxForLiteralCollections` 要求 `tuple` / `list` 类型参数使用 Python 字面量字符串传入（如 `--runner.critic-hidden-dims "(512, 256)"`，而非空格分隔的 `512 256`）；
  2. 动态按文件路径加载插件时，若未缓存模块对象，训练与测试多次调用 `load_actor_plugin` 会生成两个同名但内存身份不同的类对象。
- **解法**：在 `cli/train.py` 调用 `tyro.cli` 之前预解析 `--actor-plugin` 与 `--actor-type`，直接将具体 `BaseActorCfg` 子类绑定到动态生成的 `TrainArgs.actor` 字段；并在 `actors/registry.py` 中基于绝对路径哈希将动态模块缓存至 `sys.modules` 保证幂等性。

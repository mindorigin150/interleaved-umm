下面先给你第 1 批：**(A) 五篇工作的 failure cases/待改进点（作为切入点）** + **(B) 故事梳理 Version 1（按你给的框架写成“可直接放进 proposal/intro 的逻辑”）**。
你回复“继续”，我再给 Version 2 和 Version 3（至少两个完全不同叙事角度），并顺便把你“action_token 怎么设计/怎么证明显式优于隐式”的实验抓手也一起补齐。

---

## A) 五篇工作的 failure cases / 待改进点（你的切入点）

我按“作者明确写的 limitation + 实验/消融隐含出的失败模式 + 作为系统落地会卡住的点”三类总结。你可以把它当成“Related Work 的批判性综述骨架”。

### 1) CoVT（Chain-of-Visual-Thought）——“感知 token 内化工具箱”，但仍难做**稳健 3D mental model**
**Failure / Limitation**
- **Token bottleneck / 压缩不可逆**：把丰富视觉线索压到固定少量 token（例如 seg/depth/dino/edge 的总计 20 个），对“需要新视角/遮挡后内容/几何一致性”的任务天然吃亏；token 数量太多又会伤性能（文中 ablation：token 过大下降）。
- **专家监督偏置**：token 的语义由 SAM/DepthAnything/PIDINet/DINO 这些专家定义；专家错误会被蒸馏进 VLM（尤其真实世界长尾、遮挡、反光、透明材质等）。
- **缺少“可控动态/可控相机运动”的建模**：CoVT 强项是细粒度感知（分割/深度/边缘/patch 表征），但对 **egomotion 后会看到什么** 这种“动态 3D 想象”不是它的训练目标。
- **并非真正“统一交织推理”**：作者在 limitation 里也承认目前没有做到“自由形态地把 text thought 与 visual thought 深度交织成一个统一链条”，更多是插入视觉锚点辅助。
- **推理阶段虽不 decode，但训练阶段依赖多个 decoder**：系统复杂度与训练成本高，且不同 token 类型的对齐策略不统一（prompt-level vs feature-level）。

**可作为你切入点的“一句话”**
- CoVT 解决的是“看得更细”，不是“在脑中稳定地跑一个 3D world model”；它的 token 压缩 + 专家蒸馏范式，难覆盖 **可控视角变化、长程一致性、3D 动态**。

---

### 2) 3DThinker ——“3D latent 对齐”，但**缺少自洽的动态模拟闭环**
**Failure / Limitation**
- **强依赖 3D 教师（VGGT）特征空间**：3D mentaling 的“正确性”由 VGGT 定义；教师偏差/域外场景会直接限制上限。
- **latent 不自回归地参与后续生成**（作者 limitation 1）：3D latent 更多是“从 hidden state 抽取出来的副产物”，不是一个会被后续 token 显式读取/更新的“工作记忆”，因此很难形成真正的“循环推演/多步更新的 3D 心像”。
- **动态推理能力主要靠 RL stage 的 outcome 信号“间接推动”**：能提升，但 reward 仍相对弱（格式/答案/3D 相似），对“几何一致 + 物理合理”的强约束不足。
- **token 放置/长度敏感**：论文消融表明 token 放中间会破坏语言流，latent size 过大还会触发重复 latent 输出、答不出来（说明 latent 机制仍脆弱）。
- **更像“静态几何对齐”而非“可控视角变化”**：它从多视角学 3D 表征，但不是在推理时让模型“自己走两步看一眼再更新”。

**切入点一句话**
- 3DThinker 给了模型“3D 表征对齐”，但缺一个“动作—观测—更新”的闭环来支持稳健的、可迭代的 3D mental simulation。

---

### 3) ThinkMorph（THINKMORPH）——“显式图像 thought + 编辑/操控”，但**动作语义弱、几何度量弱**
**Failure / Limitation**
- **视觉操控多为 2D 操作（box/overlay/zoom/inpaint）**：对空间推理有帮助，但仍不足以等价于“可控相机位姿变化的 3D 视角合成”。很多空间问题需要的是“从这个角度走到另一个角度会看到什么”，不是“在同一张图上画线”。
- **可控性与度量性不足**：它的“visual thought”是生成/编辑后的图像 token，但缺少明确的 **SE(3) 动作语义**（例如 0.25m、9° 这种可累积的物理动作），因此难做严格的误差分析与约束。
- **图像生成存在误差累积风险**：交织链越长，生成偏差越可能放大；并且“生成的图像”一旦偏离真实，后续 reasoning 会被带偏（这点你草稿里已经直觉捕捉到了）。
- **数据覆盖的视觉操作空间有限**：24K 高质量数据虽强，但任务集中在拼图/走迷宫/visual search/图表 refocus；对真实世界 3D 场景的“稳健 mental modeling”覆盖不足。
- **模式切换虽是 emergent property，但也意味着不稳定**：模型会在 interleaved 与 text-only 间切换；说明 interleaving 不是总必要，什么时候需要、什么时候会误用仍是开放问题。

**切入点一句话**
- ThinkMorph 证明“显式视觉思维”能带来 emergent 能力，但它缺乏一个可度量、可组合的“动作空间”来支撑稳健 3D 视角推演。

---

### 4) Omni-View ——“generation facilitates understanding”的 3D 统一模型，但**训练/输入假设强**
**Failure / Limitation**
- **输入假设：多视角 + 相机姿态/控制**（用于 NVS/几何模块）：这更像“训练一个 3D world model”，但在许多 VQA/真实应用里你只有单视角图像/无标定位姿。
- **几何监督大量来自合成/伪 depth**：作者也提到 depth 准确度与绝对尺度仍不够，导致某些绝对度量任务受限。
- **相机控制仍不够精确**：论文在生成侧也承认 camera pose 控制存在挑战，角度变化大时帧间一致性不足。
- **推理范式不强调“interleaved CoT”**：它更多通过训练上的生成任务提升理解能力，而不是在回答问题时显式输出一串“动作→观测→更新”的思维链。
- **grounding 能力仍待验证**（作者 limitation）：3D grounding/定位仍有差距。

**切入点一句话**
- Omni-View 走的是“把 world model 学进来”的路线，但需要更弱的输入依赖、更强的动作可控性，以及把 world model 真正用到“推理链条”里。

---

### 5) MindJourney ——“测试时主动探索 + 外挂 world model”，但**世界模型与评分器会成为瓶颈**
这篇的 failure cases 作者写得最完整，你可以直接用来论证“为什么我们要把探索/模拟能力内生化并对齐到推理目标”。

**Failure / Limitation（作者明确给出的）**
- **世界模型运动不准**：forward translation 过/欠估，尺度不一致导致“走一步的距离不对”；rotation 时出现平移漂移；甚至引入 roll 导致画面倾斜。
- **不可见区域伪影/幻觉**：转到遮挡或未见区域会产生 artifacts；OOD 场景（室外/复杂纹理）会结构误解；对人/动物等可变形体崩坏（狗身体缺失）。
- **VLM 端失败**：
  - Q&A 能力不足：证据给到了也答错。
  - Scoring 失败：beam search 的“有用视角”评分会把关键帧丢掉，导致错过证据。
- **计算成本高**：TTS + video diffusion 推理开销大；更深搜索会因 world model 误差累积而收益下降（作者 ablation：Real 场景 step=3 反而掉）。
- **单入口（single portal）限制**：多图输入时不会把每张图当入口分别探索并融合（作者 limitation）。
- **world model query-agnostic**：生成的 rollout 可能与问题假设无关甚至矛盾（作者 limitation）。

**切入点一句话**
- MindJourney 证明“动作驱动的视角探索”能显著提升空间推理，但它把关键能力外包给 world model 与 scorer，带来稳定性、成本与一致性问题——这正是“内生化 interleaved 3D mental simulation”的机会点。

---
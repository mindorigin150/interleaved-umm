# 故事梳理 ver.3 (训练内化 vs 推理外接，定位：把外接探索内化为可泛化的推理链)

## 我们正在解决的问题是什么？
**让模型在不依赖脆弱外部工具的情况下，学到可泛化的 3D mental modeling；同时又保留 test-time 探索的优势。**
换句话说：把 MindJourney 式的“走动探索”从“外接 pipeline”升级为“模型内部可控的 interleaved reasoning 能力”。

---

## 为什么这个问题很重要？
- **外接工具的脆弱性**（MindJourney failure 全套）：world model 漂移、伪影、OOD、证据筛选错误——这些会把“推理系统”变成“最弱环决定上限”。
- **纯内化 latent 的带宽瓶颈**（CoVT/3DThinker 的共同痛点）：隐式压缩无法稳定覆盖跨视角/长程一致性，尤其在真实世界分布上更明显。
- **真实世界 3D mental modeling 必须同时满足：**
  - 高带宽（不丢细节）；
  - 可控性（动作/位姿可度量）；
  - 可检验性（生成证据能反证/修正）；
  - 鲁棒性（不被 world model 崩坏拖死）。

---

## 之前的方法有哪些？有什么问题？（按“内化/外接”划分更清晰）
你可以用一个 2×2 的叙事（不必画表，在文字里讲）：

1) **内化 + 隐式（CoVT, 3DThinker）**
- 强：不依赖外部工具、推理成本相对可控。
- 弱：信息压缩/teacher 约束/难做动作驱动的反事实检验；3DThinker latent 不自回归融入推理。

2) **内化 + 显式（ThinkMorph, Omni-View, Puffin）**
- ThinkMorph：显式图像 thought，但多为 2D 编辑，缺少相机运动几何硬约束。
- Omni-View：以生成促理解，学到了几何与时空，但推理链未必呈现“探索—证据—回答”的明确结构，且长程生成/控制仍难。
- Puffin：camera-as-language 打通相机几何表征，但“相机 token 如何驱动连续的空间推理与探索”仍是下一步。

3) **外接 + 显式（MindJourney）**
- 强：不改模型、plug-and-play，能立刻提升 SAT；探索是明确的。
- 弱：world model 物理一致性与 VLM 证据选择是系统性故障点；越探索越可能污染证据；多入口视角未用；world model 不 query-conditioned。

---

## 我们方法的核心是什么？有什么只有我们能做到的？
你在 V3 里要把“我们到底站哪边”说清楚：

**核心：把“探索-生成-选择-回答”这条链路变成统一模型可学习的 interleaved reasoning 策略，而不是靠外接启发式搜索。**

你可以写成 3 个设计原则（非常适合写 Method 概览）：
1) **可控探索被内化为 token-level policy**
- 模型在推理链中显式地产生 action/camera token，决定“下一步去哪里看”。

2) **证据生成是 reasoning step 的一部分（可训练、可归因）**
- 生成的中间视图不只是“工具输出”，而是训练时就要对齐到“能提高最终 answer 的可用证据”。
- 这把 MindJourney 的关键故障点（VLM scoring 丢关键帧）转化为“可学习的证据选择/利用”。

3) **用几何一致性约束抑制误差累积**
- 你可以明确把 MindJourney 的 failure 变成你的“设计目标”：
  - forward/roll/rotation drift → 需要相机一致性约束；
  - unseen region artifact → 需要不确定性/拒答/停止探索机制；
  - OOD → 需要短链、多入口、多假设而非长链单一路径。

---

## 我们获得什么新的认知？
- **3D mental modeling 的鲁棒性来自“可学习的闭环”：动作→视图→证据→修正，而不是单次的表示增强。**
- test-time scaling 的本质不是采样更多 CoT，而是扩展“可验证的多模态证据空间”；你的方法是把这种扩展方式内化到模型结构与训练目标里。

---

## 可以预料到的问题（V3 版回答）
1) **误差累积**：在 V3 里你可以把它定义成“闭环稳定性问题”，然后强调：你不是无限生成，而是学习何时停止、何时切回纯文本（借 ThinkMorph 的 mode switching 作为合理现象）。
2) **与 Agent/Tool 区别**：
- Agent 往往“外部环境交互 + 黑箱工具”；
- 你强调“统一模型内部可微/可对齐的推理链”，并且把 world model 的不稳定性变成训练中可见的误差源来抑制。
3) **与 MindJourney 区别**：
- MindJourney = 外接 world model + 启发式 search + VLM scoring；
- 你 = 内化策略 + 训练时学会证据使用 + 几何一致性约束，目标是把最脆弱的两个点（world model 漂移、证据选择失败）从系统瓶颈变成可优化对象。

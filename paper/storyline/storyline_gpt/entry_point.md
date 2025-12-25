## 1) 六篇工作的 failure cases & 待改进点（你的切入点）

对齐到一个统一视角：**3D mental modeling 失败到底是哪里坏了**——是“表示不够”（latent 太窄）、“控制不准”（camera/action 不可度量）、“一致性崩”（越走越漂）、还是“证据选择错”（search/评分没挑到关键信息）。

### A. 3DThinker（Think with 3D mentaling）
**论文显式/隐含的 failure / 局限：**
- **Latent 不是自回归地参与后续推理**：作者在 limitation 里说 latent 从最后层 hidden state 提取，但“并未自回归地融入框架”，意味着它更像“旁路特征”，而不是像人一样“想象→再利用想象继续推理”。
- **latent size/位置敏感**：latent 太大出现重复 `<latentstart>`、影响自然语言输出；latent 插在中间会导致语义/文本崩坏（作者 ablation 里性能大幅下降）。
- **几何监督依赖 teacher（VGGT）**：虽然推理时不依赖，但训练的几何上限/偏差会被 teacher 约束住；teacher 对某些场景的失败会“蒸馏进模型”。
- **动态/长程空间推理仍弱**：他们在 MindCube 子任务（如 rotation）上需要 RL 才拉起来，说明仅“静态 3D latent 对齐”不足以覆盖“运动后视角变化/路径相关”的推理。

**你可以抓的切入点：**
- 3DThinker 解决“有 3D latent”，但**没解决“latent 如何变成可迭代的心智模拟过程”**；你的 interleaved `<action>→<image>` 就是把 mentaling 变成“可执行/可验证”的过程。
- 他们的 latent 仍是“内部连续向量”，可解释性依赖 projector；你如果走“显式图像生成”，可解释性与可监督性都更直接，但要面对一致性漂移问题（你也已经预感到了）。

---

### B. CoVT（Chain-of-Visual-Thought）
**论文显式/隐含的 failure / 局限：**
- **核心 trade-off：token 数与对齐难度**：seg token 太少不够表达；太多（32）性能下降，说明“隐式压缩+对齐”在容量/优化上很脆弱。
- **监督强依赖外部专家的 pseudo-GT**（SAM/DepthAnything/PIDINet/DINO）：专家有偏差→token 学到偏差；尤其真实世界噪声、遮挡、反光会放大这种误差传递。
- **“仍然不是完整的 interleaved 推理”**：他们自己在 limitation 里承认：生成视觉 thoughts，但**没有和自由文本推理真正无缝交织成统一链**（更多是先生成一套 tokens 再用）。
- **效率/推理长度开销**：他们补充实验里也提到时间成本增加，且部分来自“输出更长更细的描述”。

**你可以抓的切入点：**
- CoVT 的隐式 token 本质是“压缩后的感知工具箱”，强在细粒度感知，但弱在：
  1) **压缩必然损失信息**（尤其对 3D/跨视角一致性）；
  2) token 不是物理可执行的“动作结果”，更难表达“我往左走 1m 后会看到什么”。
- 你可以把你的贡献写成：**从“感知 token”走向“可执行的视觉模拟”**，即不只看见边界/深度，而是能生成下一视角的证据来推理。

**建议你做的一个“证明隐式压缩丢信息”的实验点子（很关键）：**
- 在同一 base 模型上控制“中间带宽”对比：
  - CoVT-style：固定 K 个视觉 token（比如 20/40/80），对齐 depth/seg 等；
  - Ours-style：固定生成分辨率/步数预算（等价计算量），生成下一视角图像；
  - 在**需要微小视角差异**才能判别的任务上（相对遮挡、近远顺序、微小旋转后目标出现/消失）比较曲线：bandwidth 增大时谁更稳、谁更快饱和。
  这能把“隐式压缩瓶颈”做成定量结论。

---

### C. ThinkMorph（multimodal interleaved CoT：生成/编辑图像 token）
**论文显式/隐含的 failure / 局限：**
- **视觉操作的“必要性”并不总成立**：他们自己分析过 ChartQA 场景里 interleaving 可能只是“补充”，甚至 text-only 更强；还出现 autonomous mode switching（模型自己切到纯文本）。
- **视觉思维动作类型有限**：训练的 manipulation 多为高亮/画框/路径/拼图等“可验证编辑”，对真实世界的连续 3D 运动与几何一致性不做硬约束。
- **依赖 unified model 的生成能力与稳定性**：interleaved image token 一旦生成质量下降，反而污染推理；且这类模型的生成/理解梯度冲突本身就难训。

**你可以抓的切入点：**
- ThinkMorph 是“会画”，但你要强调：你的目标不是一般的 visual manipulation，而是**“相机驱动的、物理一致的跨视角证据生成”**。
- 你可以把自己的动作空间定义得更“物理”（SE(3)、camera pose），从而把 ThinkMorph 的“画框”升级为“走动/转身/抬头后的视图”，这是你和 ThinkMorph 的核心区隔点。

---

### D. Omni-View（3D unified understanding & generation）
**论文显式的 limitation：**
- **相机位姿控制仍不够精确**（他们在 NVS/生成质量讨论里暗示 pose 控制挑战）。
- **几何模块训练依赖合成深度**：作者明确说“实际几何预测可能不够准”。
- **长程 world generation / grounding 仍不足**：作者 limitation 里说 grounding 能力待验证、长程世界生成欠缺，未来要 RL 来增强。

**你可以抓的切入点：**
- Omni-View 是“以生成促理解”的架构范式，但它更像“模型本身学会 NVS/深度/pose”，并不等同于“推理时 interleaved 的心智模拟链”。
- 你的故事可以写成：Omni-View 证明“生成能学到几何”，但仍缺少**“生成如何被组织成可控、可验证、可用来回答问题的 reasoning trajectory”**（这正是你要做的）。

---

### E. MindJourney（test-time scaling + world model 主动探索）
**论文非常具体的 failure cases（你可以直接引用为痛点类型）：**
- **world model 物理一致性崩**：前进尺度不准、意外 roll、旋转夹带平移、未观测区域伪影、OOD 场景结构误解、动物/人形体崩。
- **VLM 端失败**：Q&A 能力不够；更关键是**scoring 没保留最有用视图**（证据选择失败）。
- **search depth 反噬**：走远后生成质量下降导致性能下降（SAT-Real）。
- **多图输入未充分利用**：论文 limitation 里说多视角没当作多个入口 portal。
- **world model 不 query-conditioned**：可能生成与问题假设无关甚至矛盾的视图。

**你可以抓的切入点：**
- MindJourney 的本质问题是：它把“心智模拟”外包给一个工具型 world model，于是失败来自“工具不可靠 + 证据选择不可靠”。
- 你的切入点可以是：**把探索与生成内化进 UMM 的 interleaved reasoning 里，并通过相机几何/动作可度量约束减少漂移**；同时让“证据选择”变成可学习的 policy（而不是 prompt+打分的脆弱启发式）。

---

### F. Thinking with Camera（Puffin：camera as language）
**论文显式的局限/失败倾向：**
- **roll 最难**：他们明确解释数据偏置（roll 样本少）+ roll 改变重力方向导致常识布局被打破，易产生空间错觉。
- **固定分辨率与裁剪影响几何线索**：512 训练、central crop+resize 可能丢掉关键透视线索。
- **仅用离散 camera 参数控制生成不够稳**：需要 pixel-wise camera map 才能避免畸变/倒置错觉（论文 ablation）。
- **评估困难**：生成图的 camera error 用离线标定器评估，作者承认对细微差异很模糊。

**你可以抓的切入点：**
- Puffin 解决了“camera token/相机几何如何进入模型语言空间”的表示问题，但并不自动带来“3D mental modeling 的推理链”。
- 你可以把 Puffin 当成“动作/位姿 token 设计”的重要前置工作：**你的 action_token/camera_token 若没有度量性，探索会退化为语言想象**；Puffin 给了一个强参照：离散参数 + dense camera map 才能稳。

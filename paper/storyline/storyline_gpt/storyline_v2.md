# 故事梳理 ver.2 (action/camera token 度量化为主线)

## 我们正在解决的问题是什么？
**如何让模型学会“可度量、可组合、可验证”的 3D mental modeling**：
不仅能说“向左走”，而是能在推理链里输出一个**严格定义的动作（相机位姿增量 / SE(3)）**，并据此生成或预测下一视角，再用新视角证据完成空间推理。

**3D mental modeling 需要一个“度量化动作接口”，否则 interleaved reasoning 只是语言幻想。**

---

## 为什么这个问题很重要？
- **空间推理的核心难点不是“描述”，而是“可度量的视角变化后果”**：很多 SAT/视角转换题目失败的原因不是语义不懂，而是缺乏“我转 9° / 前进 0.25m 会看到什么”的可预测机制。
- **纯语言动作不可避免地引入歧义**：
  - 方向是扇形语义（“向左”）而不是向量；
  - 距离/角度是非度量语言符号，难区分 30° vs 32°；
  - “参照系”含混（以自我为中心/以物体为中心/以世界为中心）。
- **一旦动作不度量，后续的生成/探索会出现系统性漂移**：MindJourney failure cases 本质上就是“动作→视图”映射不稳（forward 尺度、roll、rotation 漂移）。

---

## 之前的方法有哪些？有什么问题？（从“动作接口”角度重述六篇）
**大家都在 interleave，但缺了一个统一的“可度量动作语言”。**

1) **CoVT：有连续视觉 token，但无动作度量**
- 优点：解决“感知带宽”问题（seg/depth/edge/dino）。
- 关键缺口：token 表示的是感知结果，不是动作；对“我移动后会看到什么”的 counterfactual 仍然要靠语言/猜。

2) **3DThinker：有 3D latent，但仍缺动作→证据的闭环**
- 优点：把几何对齐到 VGGT，让模型内部有 3D 表示。
- 缺口：latent 没有自回归参与推理链的“状态更新”，更缺“动作驱动的视角转换机制”。

3) **ThinkMorph：有显式图像 thought，但动作语义仍弱**
- 优点：真正做到了 text↔image 的交织。
- 缺口：主要是“2D可验证编辑”（画框、画路径、拼图），对真实世界的相机运动（SE(3)）没有统一的度量接口与一致性约束。

4) **Omni-View：在训练中用 pose/depth 促进理解，但推理链不是动作驱动**
- 优点：证明“生成（NVS+几何）能促进理解”。
- 缺口：更像“训练范式/架构”，不是“推理时的可控动作链”；且 pose 控制、深度绝对尺度等仍是瓶颈。

5) **MindJourney：动作空间是度量的，但 world model 不可靠 + 证据选择会错**
- 亮点：明确用 SE(3) 动作 + video world model 做 test-time exploration。
- failure：world model 漂移（forward 尺度、roll、rotation+translation）、伪影、OOD 崩；VLM 打分把关键帧丢掉。

6) **Puffin（Thinking with Camera）：camera-as-language 成功，但“camera-as-action”还未闭环到推理链**
- 亮点：用 camera token + camera map 解决“相机几何进入模型”的 modality gap。
- 局限：roll 难、分辨率/裁剪损失几何线索；离散参数不足以稳定控制生成，必须靠 camera map。

---

## 我们方法的核心是什么？有什么是只有我们可以做到的？

**核心链路：**
`<text_thought>` → `<action_token (metric)>` → `<image_thought (generated/validated)>` → `<text_thought>` → …

**我们独有的点：**
1) **把 action_token 做成“相机语言（camera-as-language）”的度量化扩展**
- 不是“向左一点”，而是 **Δpose / Δyaw Δpitch Δroll / Δx Δy Δz** 等可度量 token（离散 bin 或连续 head 输出均可）。
- 你可以明确写：*action token 必须满足（i）可组合，（ii）可逆/可验证，（iii）可落到 SE(3) 或等价参数化。*

2) **显式生成作为可检验的证据，而不是隐式压缩**
- 对比 CoVT：CoVT 把视觉压缩进固定 token 数里；你把“动作后视角”显式生成出来，避免压缩瓶颈。

3) **在推理链里引入“几何一致性约束/自校验”来对抗漂移**
- 这里你可以借 Puffin 的启发：仅离散参数可能不够，必要时引入 dense camera map 或者 “camera-aware feature” 做约束。
- 目标是避免 MindJourney 那种 forward/roll drift：你不只是让模型生成图，还要求图在相机约束下自洽。

---

## 我们获得什么新的认知？
- **interleaved reasoning 是否有效，取决于中间步骤是否可度量且可验证**。
- “视觉 token 更多”≠“3D mental model 更强”；没有动作接口，模型无法做真正的 3D counterfactual reasoning。

---

## 可以预料到的问题（以及你在论文里提前怎么答）
1) **误差累积（越生成越漂）**
- 在 V2 叙事里，你可以把它明确归因于“动作接口不可验证/几何约束不足”。
- 提前给出原则：短步、多次校验；必要时做 mode switching（不需要时不生成）。

2) **这像 tool call 吗？**
- 你的回答：工具调用常是“不可度量的自然语言 + 外部黑箱”。你强调 action_token 的度量性 + 生成结果的几何一致性验证，使其成为“可学习的内部推理语言”，不是 heuristic 调工具。
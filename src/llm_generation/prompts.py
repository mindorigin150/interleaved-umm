# src/llm_generation/prompts.py

TASK1_SYSTEM_PROMPT = """You are an expert in 3D spatial reasoning and visual perception. 
Your task is to analyze camera movements around a static object and predict the resulting views step-by-step.
You must provide a coherent, natural language explanation for each step of the movement."""

# Round 1 & Intermediate Rounds: 解释动作 -> 产生图片
# 输入：当前状态描述，即将执行的动作
# 目标：解释为什么这个动作会导致下一张图的样子
STEP_GENERATION_PROMPT = """
**Current Status:**
The camera is currently positioned as shown in the previous image.
We are now performing the following movement: **Rotate {degrees} degrees {direction}**.

**Target Visualization:**
This movement results in the view shown in **<image_start>[{next_image_key}]<image_end>**.

**Your Task:**
Provide a short, logical reasoning step that bridges the current view to this new view.
1. Briefly mention the rotation action.
2. Describe how the visual features of the object (e.g., visible sides, occlusion) change due to this rotation.
3. Conclude by naturally introducing the new view.

**Constraint:**
- Write as if you are predicting the view, but you are "verifying" it against the provided target image.
- Do NOT explicitly say "The user provided image X". Instead, say something like "Rotating X degrees reveals..." or "This brings us to..."
- Keep it concise (1-2 sentences).
"""

# Final Round: 验证最终图片 -> 选择选项
# 输入：最后生成的推理图
# 目标：选出正确选项
FINAL_VERIFICATION_PROMPT = """
**Verification:**
We have completed the full rotation of {total_angle} degrees {direction}.
The view we have generated is **<image_start>[{final_image_key}]<image_end>**.

**Your Task:**
Compare this generated view with the four options provided in the original question:
A. <image_start>[image_A]<image_end>
B. <image_start>[image_B]<image_end>
C. <image_start>[image_C]<image_end>
D. <image_start>[image_D]<image_end>

Select the option that matches our generated view.
Explain your choice briefly and conclude with the final answer tag.
"""

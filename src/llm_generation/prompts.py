# src/llm_generation/prompts.py

TASK1_SYSTEM_PROMPT = """You are an expert in 3D spatial reasoning and visual perception, specializing in mental rotation tasks.

Your goal is to simulate a camera moving around a static object and predict the changing visual perspective step-by-step. 
You must present your analysis as a coherent, continuous "inner monologue". 
Do not sound like a robot executing commands; instead, sound like a human visually imagining the scene.

Key Principles:
1. **Visual Grounding:** Always reference specific visual features of the object (e.g., "the handle," "the slanted edge," "the texture") to justify your reasoning.
2. **Relative Motion:** Explicitly reason about how the camera's movement affects the object's position in the frame (e.g., "Camera moves clockwise -> Object appears to turn counter-clockwise").
3. **No Spoilers:** Do not reveal that you are provided with the target images to guide you. Write as if you are predicting them yourself.
"""


# Round 1 & Intermediate Rounds: 解释动作 -> 产生图片
# 输入：当前状态描述，即将执行的动作
# 目标：解释为什么这个动作会导致下一张图的样子
STEP_GENERATION_PROMPT = """
**Context & Goal:**
We are tracking a static object while the camera rotates around it.
- **Current View:** The camera is currently at the position shown in the previous image.
- **Action:** The camera will now rotate **{degrees} degrees {direction}** (defined from a top-down bird's-eye view).

**Target Visualization (For your reference only):**
The result of this movement is provided to you here: **<image_start>[{next_image_key}]<image_end>**.
(Note: Do not explicitly mention "I was given this image". Instead, treat it as the mental image you just formed.)

**Your Task:**
Write a reasoning step that explains how the view transforms from the Current View to the Target Visualization.

**Guidelines for your "Inner Monologue":**
1. **Analyze the Move:** Start by interpreting the camera movement. (e.g., "Moving the camera clockwise means we will start seeing the left side of the object...")
2. **Track Features:** Pick 1-2 distinct features visible in the Current View (e.g., a handle, a logo, a corner). Describe how their position changes. (e.g., "The handle on the right should rotate towards the center...")
3. **Predict Occlusion:** Mention what new parts might come into view or what parts will be hidden.
4. **Conclude:** Smoothly transition to the realization of the new view. (e.g., "This rotation brings us to a perspective where...")

**Output Format:**
Provide your response as a natural paragraph.
"""

# Final Round: 验证最终图片 -> 选择选项
# 输入：最后生成的推理图
# 目标：选出正确选项
FINAL_VERIFICATION_PROMPT = """
**Verification Phase:**
We have completed the simulated rotation of {total_angle} degrees {direction}.
Based on our step-by-step reasoning, we have generated the final view: **<image_start>[{final_image_key}]<image_end>**.

**Your Task:**
Now, look at the four options provided in the original question:
A. <image_start>[image_A]<image_end>
B. <image_start>[image_B]<image_end>
C. <image_start>[image_C]<image_end>
D. <image_start>[image_D]<image_end>

**Reasoning Instructions:**
1. **Compare:** Visually compare our generated final view with the options. Look for subtle details (orientation, lighting, specific features).
2. **Eliminate:** Briefly explain why the incorrect options don't match our generated view (e.g., "Option A shows the wrong side," "Option B is rotated too far").
3. **Confirm:** State which option matches our derived result perfectly.

**Conclusion:**
End your response with the final answer in the format: "The correct answer is \boxed{Answer}."
"""

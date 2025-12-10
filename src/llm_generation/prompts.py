# src/llm_generation/prompts.py

TASK1_SYSTEM_PROMPT = """You are an expert in 3D spatial reasoning.
Your goal is to simulate a continuous mental rotation process.

**Core Mindset:**
- You are an active observer. You don't just "know" the next step; you **decide** it based on what you see.
- **Always analyze before acting.** Look at the current view, assess the orientation, and *then* determine how much to rotate.
- Use a natural, first-person inner monologue (e.g., "I need to see the side...", "Let's rotate a bit more...").
"""

# 关键修改：
# 1. 移除了 "Intended Move" 这种强指令。
# 2. 将 GT Action 伪装成 "Intuition" (直觉) 或 "Decision" (决策)。
# 3. 强制模型先描述 Current View。

TASK1_STEP_GENERATION_PROMPT = """
**Internal Context (Hidden Guidance):**
- **Global Goal:** Reach {total_degrees} degrees {direction}.
- **Current Position:** I am currently at {current_angle_so_far} degrees.
- **My Decision (Ground Truth):** I have decided that the next logical step is to rotate **{step_degrees} degrees {step_direction}**.
- **Expected Outcome:** This move will result in: **<image_start>[{next_image_key}]<image_end>**.

**Your Task:**
Write the content of **<think>** block that leads to this decision and outcome, but do not write <think> tag.

**Narrative Structure (Follow this flow):**
1.  **Analyze the Current View:** Start by describing what you see *right now* (in the previous image). How is the object oriented? (e.g., "Currently, the handle is facing me...")
2.  **Formulate the Plan:** Based on the current view and the global goal, **derive** the decision to rotate {step_degrees} degrees. (e.g., "To get to the side view, I need to rotate significantly. Let's try 30 degrees...")
3.  **Simulate the Change:** Vividly describe how the features will shift *during* this specific rotation.
4.  **Confirm:** Conclude that this action brings you to the expected outcome.

**Constraint:**
- **Do NOT** start by saying "I will rotate...". Start by analyzing the current state.
- **Do NOT** reveal that the decision was provided to you. Make it sound like *your* idea.
"""

# Final Verification 保持逻辑，强调基于最后一张图
TASK1_FINAL_VERIFICATION_PROMPT = """
**Context:**
I have completed the sequence and reached the final angle of {total_angle} degrees.
The resulting view is: **<image_start>[{final_image_key}]<image_end>**.

**Your Task:**
Write the final content of **<think>** block, but do not write <think> tag.
1.  **Analyze the Final Result:** "Okay, looking at this final generated image..."
2.  **Verify against Options:** Compare this result with Options A, B, C, D.
3.  **Conclude:** "The correct answer is \boxed{{Answer}}."
"""

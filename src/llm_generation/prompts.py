# src/llm_generation/prompts.py

TASK1_SYSTEM_PROMPT = """You are an expert in 3D spatial reasoning.
Your goal is to simulate a continuous mental rotation process.

**Core Mindset:**
- **Active Observer:** You are strictly an observer and decision-maker.
- **Natural Monologue:** Write your reasoning as a fluid stream of consciousness. Avoid robotic structures.
- **The Loop:** Observe -> Assess Gap -> Decide.
- **Constraint:** Your reasoning must end **exactly** when you decide the action.
"""

TASK1_STEP_GENERATION_PROMPT = """
**Internal Context (Hidden Guidance):**
- **Global Goal:** Reach {total_degrees} degrees {direction}.
- **Current Status:** You are currently looking at the view at **{current_angle_so_far} degrees**.
- **Decision to make:** You need to decide to rotate **{step_degrees} degrees {step_direction}**.

**Your Task:**
Write the content of the **<think>** block.

**Style Guide:**
- Write a **single, flowing paragraph**.
- **Start** by vividly describing the current view (what features are visible? how is it oriented?).
- **Then**, compare this view to your global goal. How much further do you need to go?
- **Finally**, derive the next logical step and state your decision.

**Constraints:**
- **NO** bullet points or numbered lists.
- **NO** bold headers.
- **Stop** immediately after the decision.
"""

TASK1_FINAL_VERIFICATION_PROMPT = """
**Context:**
I have completed the final rotation.
The resulting view is: **<image_start>[{final_image_key}]<image_end>**.
The target was {total_angle} degrees.

**Your Task:**
Write the final content of **<think>** block.

**Style Guide:**
- Write a **natural conclusion**.
- "Okay, the rotation is complete. Looking at this final image..."
- Verify if this result matches the target angle and compare it with the options (A, B, C, D).
- Explain why Option {correct_label} is the best match visually.

**Constraints:**
- **NO** bullet points or numbered lists.
- Do NOT use \\boxed{{}}. Just conclude with text.
"""






# Task 3 System Prompt: 强调排序和连续性
TASK3_SYSTEM_PROMPT = """You are an expert in spatio-temporal reasoning.
Your task is to reconstruct the correct chronological order of shuffled images by simulating a continuous camera movement.

**Core Mindset:**
- **First-Person Explorer:** You are moving the camera yourself. Write your thoughts as a continuous, natural inner monologue (e.g., "I see the angle changing...", "This looks like...").
- **The Detective:** As you rotate, actively look for matches with the candidate images. When you find one, react to it naturally.
- **Fluidity:** Do NOT use numbered lists, bullet points, or bold headers (like **Analysis**). weave your observation, matching logic, and decision into a single coherent paragraph.
- **Constraint:** Your reasoning must end **exactly** when you decide the action.
"""



# Task 3 Step Generation: 包含两种情况（普通旋转 vs 发现关键帧）
TASK3_STEP_GENERATION_PROMPT = """
**Internal Context (Hidden Guidance):**
- **Current Status:** You are currently looking at the view at **{current_angle_so_far} degrees**.
- **Match Info:** {match_status_hint}
- **Decision to make:** You need to decide to rotate **{step_degrees} degrees {step_direction}**.

**Your Task:**
Write the content of the **<think>** block.

**Style Guide:**
- Write a **single, flowing paragraph**.
- **Start** by observing the current image details (orientation, visible features).
- **Then**, naturally transition to checking the candidate images. If the "Match Info" indicates a match, describe the visual evidence that confirms it (e.g., "Wait, this specific angle of the handle matches Image X perfectly...").
- **Finally**, conclude with your decision for the next move based on the need to find the remaining images.

**Constraints:**
- **NO** bullet points or numbered lists.
- **NO** bold section headers (e.g., avoid "**Analysis:**").
- **Do NOT** reveal that the match info was provided to you. "Discover" it visually.
- **Stop** immediately after stating your decision.
"""



# Task 3 Final Verification: 总结排序并选出选项
TASK3_FINAL_VERIFICATION_PROMPT = """
**Context:**
I have completed the full rotation trajectory.
The final view is: **<image_start>[{final_image_key}]<image_end>**.
I have identified the sequence of the candidate images during the process.

**Your Task:**
Write the final content of **<think>** block.

**Style Guide:**
- Write a **natural summary** of the journey.
- Start by observing the final result.
- Then, recount the sequence you discovered step-by-step (e.g., "Retracing my steps, I first encountered Image 2, then...").
- Finally, compare this sequence with the options and conclude with the correct choice.

**Constraints:**
- **NO** bullet points or numbered lists.
- Do NOT use \\boxed{{}}. Just conclude with text.
"""

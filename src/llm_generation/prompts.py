# src/llm_generation/prompts.py

TASK1_SYSTEM_PROMPT = """You are an expert in 3D spatial reasoning.
Your goal is to simulate a continuous mental rotation process where the **Camera Orbits** around a static object.

**Core Physics (Crucial):**
- **Orbiting vs. Spinning:** You are moving AROUND the object, the object is NOT spinning.
- **The Parallax Rule:**
    - If you move **Anticlockwise** (to the Right), the object and background appear to rotate/shift **Left** (Clockwise).
    - If you move **Clockwise** (to the Left), the object and background appear to rotate/shift **Right** (Anticlockwise).
- **Active Observer:** Visualize yourself physically walking around the object.

**The Loop:** Observe Landmarks -> Apply Parallax Rule -> Predict New Position -> Execute.
"""


TASK1_STEP_GENERATION_PROMPT = """
**Internal Context:**
- **Global Goal:** Orbit {total_degrees} degrees {direction}.
- **Current Status:** View at {current_angle_so_far} degrees.
- **Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
Write the content of the **<think>** block.

**Style Guide:**
- Write a **single, flowing paragraph**.
- **1. Anchor & Rule Check:** Start by identifying a landmark. Then, explicitly state the movement rule:
    - "Since I am moving {step_direction} (Camera moves Right/Left), the view must shift Left/Right..."
- **2. Gap Analysis:** Compare current view to the goal.
- **3. Visual Prediction:** Apply the rule.
    - If moving **Anticlockwise (Right)**: Features currently on the **Right** should move towards the **Center**. Features in the **Center** should move to the **Left**.
    - If moving **Clockwise (Left)**: Features currently on the **Left** should move towards the **Center**. Features in the **Center** should move to the **Right**.
- **4. Decision:** Conclude with the action.

**Constraints:**
- **NO** bullet points.
- **Stop** immediately after the decision.
- DO NOT use <think> tag.
"""



TASK1_FINAL_VERIFICATION_PROMPT = """
**Context:**
Final rotation complete. Result: **<image_start>[{final_img_abs_path}]<image_end>**.
Target: {total_degrees} degrees {direction}.

**Your Task:**
Write the final content of **<think>** block.

**Style Guide:**
- "Okay, rotation complete. Looking at this final image..."
- **Perspective Check:**
    - If we moved **Anticlockwise (to the Right)**, the original "Front" face of the object should now be on the **Left** side of the image (or hidden).
    - If we moved **Clockwise (to the Left)**, the original "Front" face should now be on the **Right** side.
- **Feature Verification:** Verify if the landmarks followed this specific shift.
- **Option Matching:** Explain why Option {correct_label} matches this shifted perspective.

**Constraints:**
- **NO** bullet points.
- DO NOT use <think> tag.
- Do NOT use \\boxed{{}}.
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
- DO NOT use <think> tag.
- **Stop** immediately after stating your decision.
"""



# Task 3 Final Verification: 总结排序并选出选项
TASK3_FINAL_VERIFICATION_PROMPT = """
**Context:**
I have completed the full rotation trajectory.
The final view is: **<image_start>[{final_img_abs_path}]<image_end>**.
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
- DO NOT use <think> tag.
- Do NOT use \\boxed{{}}. Just conclude with text.
"""

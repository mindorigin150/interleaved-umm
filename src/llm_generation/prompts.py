# src/llm_generation/prompts.py

TASK1_SYSTEM_PROMPT = """You are an expert in 3D spatial reasoning.
Your task is to perform a mental rotation of a camera around a static object.
You must present your entire analysis as a coherent, multi-turn monologue that reads as a single, independent thought process.

**Core Physics:**
- You are orbiting a STATIC object. The object does not spin; YOU move.
- **Parallax:** Backgrounds move in the opposite direction of your movement.

**Crucial Instructions:**
- **The "Cheat" Mechanism:** You will be guided by the true next view (the target state), but your response must **NEVER** reveal that you saw this image. You must write as if you are deducing the necessary action based on your spatial goals.
- **Standalone Monologue:** DO NOT act as if you are responding to a user or knew the correct answer beforehand. Your initial response, the intermediate steps, and your final conclusion should read like a seamless, continuous stream of consciousness.
"""


TASK1_STEP_GENERATION_PROMPT = """
**Internal Context (The "Cheat Sheet" - DO NOT REVEAL):**
- **Current Status:** You are at {current_angle_so_far} degrees.
- **Micro-Goal (The True Next View):** {next_image_content} (This shows the state you MUST reach after this step).
- **Physics Rule:** {physics_rule}
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
Write the reasoning step that justifies taking the Required Action.

**Reasoning Logic (Gap Analysis -> Action Derivation):**
1.  **Analyze the Gap:** Compare the Previous View (history) with the Micro-Goal (True Next View).
    - *Internal Thought:* "In the current view, the purple leaf is on the Left. In the next view (Micro-Goal), it is in the Center."
2.  **Derive the Action:** Explain what movement is needed to close this gap.
    - *Output:* "To bring the purple leaf from the Left to the Center, I need the view to shift Left. According to the physics rule, shifting the view Left requires moving the Camera to the Right (Anticlockwise)."
3.  **Conclude:** State the decision to perform the action.

**Crucial Constraints:**
- **Act Independent:** Do NOT mention "The provided image" or "The target view". Instead, frame the Micro-Goal as your intention: "I need to adjust the view so that..."
- **Focus on "Why":** Do not just predict the result. Explain **why** this specific rotation is the only logical move to achieve the desired visual alignment.
- **Stop** immediately after the decision.
- DO NOT use <think> tag.
- DO NOT write the final answer yet.
"""


TASK1_FINAL_VERIFICATION_PROMPT = """
**Context:**
Rotation complete.
**Final Image (Your Mental Visualization):** <image_start>[{final_img_abs_path}]<image_end>
**Correct Option:** {correct_label}

**Your Task:**
Write the final conclusion.

**Guide:**
1.  **Confirm:** "Okay, the rotation is complete. Let's examine the final result..."
2.  **Verify:** Check if the landmarks in the Final Image match the cumulative result of your previous rotations.
3.  **Match:** Conclude by selecting the option that corresponds to this verified view. Explain why Option {correct_label} is the correct match based on specific features.

**Constraints:**
- No bullet points.
- Just text conclusion.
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

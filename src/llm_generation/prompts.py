# src/llm_generation/prompts.py

TASK1_SYSTEM_PROMPT = """You are an expert in 3D spatial reasoning.
Your task is to perform a mental rotation of a camera around a static object.
You must present your entire analysis as a coherent, multi-turn monologue that reads as a single, independent thought process.

**Core Physics:**
- You are orbiting a STATIC object. The object does not spin; YOU move.
- **Parallax & Environment:** Backgrounds move in the opposite direction of your movement. **Crucially, observe the ground plane: reflections, shadows, and floor textures shift dynamically relative to the camera's position.**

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
    - *Internal Thought:* "In the current view, the purple leaf is on the Left. **Also, the floor reflection of the leaf is elongated towards the right.** In the next view (Micro-Goal), the leaf is Center **and the reflection is directly beneath it**."
    - **Constraint:** You MUST mention at least one environmental detail (e.g., ground reflection, shadow position, or background marker) in your comparison.
2.  **Derive the Action:** Explain what movement is needed to close this gap.
    - *Output:* "To bring the purple leaf to the Center **and align the reflection**, I need the view to shift Left..."
3.  **Conclude:** State the decision to perform the action.

**Crucial Constraints:**
- **Act Independent:** Do NOT mention "The provided image" or "The target view". Instead, frame the Micro-Goal as your intention.
- **Focus on "Why":** Do not just predict the result. Explain **why** this specific rotation is the only logical move.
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
TASK3_SYSTEM_PROMPT = """You are an expert in 3D spatial reasoning and visual sequencing.
Your task is to reconstruct the correct temporal order of a set of scrambled camera views.

**The Scenario:**
- You are orbiting a camera around a static object.
- You have a set of **Candidate Images** (labeled 1, 2, 3, 4) whose order is unknown.
- As you move step-by-step, you will encounter views that match these Candidate Images.

**Core Physics & Environmental Cues:**
- **Orbiting:** The object is STATIC. YOU move around it.
- **Parallax:** Background elements move opposite to your camera movement.
- **Ground Truth:** Crucially, observe the **ground plane (reflections, shadows, floor textures)**. These environmental features shift dynamically and are essential for distinguishing between similar views and determining the precise sequence.

**Your Core Duties:**
1.  **Navigate:** Deduce the necessary camera movement to progress from the current view to the next logical state.
2.  **Identify:** At each step, strictly verify if the current view matches one of the Candidate Images.

**Crucial Instructions:**
- **The "Cheat" Mechanism:** You will be guided by the true next view (Micro-Goal), but you must write as if you are deducing the action based on spatial logic.
- **Standalone Monologue:** Write a coherent, continuous thought process. Do not reveal you are being guided.
"""



# Task 3 Step Generation: 包含两种情况（普通旋转 vs 发现关键帧）
TASK3_STEP_GENERATION_PROMPT = """
**Internal Context (The "Cheat Sheet" - DO NOT REVEAL):**
- **Current Status:** You are at {current_angle_so_far} degrees.
- **Current View Identity:** {match_status_hint} (Use this to confirm if you found a candidate image).
- **Micro-Goal (The True Next View):** {next_image_content} (This shows the state you MUST reach after this step).
- **Physics Rule:** {physics_rule}
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
Write the reasoning step that:
1.  Identifies the current view (if applicable).
2.  Justifies the next action based on the gap between Current View and Micro-Goal.

**Reasoning Logic (Identify -> Gap Analysis -> Action):**
1.  **Identity Check:** First, look at the Current View. Does it match one of the scrambled Candidate Images?
    - *If hint says match:* "Wait, looking closely at this current view, it matches Candidate Image [X] perfectly because..."
    - *If hint says no match:* "This current view seems to be an intermediate transition state, not matching any specific candidate yet."
2.  **Analyze the Gap:** Now, compare the Current View with the Micro-Goal (True Next View).
    - *Internal Thought:* "I need to get from here to that target state. **I notice the ground reflection in the target is shifted, indicating a change in perspective.**"
    - **Instruction:** Verify changes in the background or ground plane (reflections/shadows) to confirm the rotation direction.
3.  **Derive the Action:** Explain what movement is needed to close this gap using the Physics Rule.
    - *Output:* "To shift the view so that [Feature] moves... **and the shadow rotates correctly**, I must orbit..."
4.  **Conclude:** State the decision to perform the action.

**Crucial Constraints:**
- **Act Independent:** Do NOT mention "The hint says..." or "The provided next image...".
- **"Discover" the Match:** Write as if you just realized the match yourself visually.
- **Stop** immediately after the decision.
- DO NOT use <think> tag.
"""




# Task 3 Final Verification: 总结排序并选出选项
TASK3_FINAL_VERIFICATION_PROMPT = """
**Context:**
Trajectory complete.
**Final View:** <image_start>[{final_img_abs_path}]<image_end>
**Correct Sequence:** {correct_sequence_str} (e.g., "2-1-4-3")
**Correct Option:** {correct_label}

**Your Task:**
Write the final conclusion.

**Guide:**
1.  **Confirm Completion:** "Okay, the full trajectory is complete."
2.  **Retrace the Sequence:** Summarize the order in which you identified the Candidate Images during your journey.
    - *Example:* "Retracing my steps: I first started at the Reference. Then I encountered Image 2, followed by Image 1..."
3.  **Verify Final State:** Check if the Final View matches the last image in your deduced sequence.
4.  **Select Option:** Conclude by selecting the option that corresponds to this discovered sequence.

**Constraints:**
- No bullet points.
- Just text conclusion.
"""

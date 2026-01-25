# src/cot_generation/prompts.py

"""
system 是 system prompt, question 是原始问题
假设 len(chain) == 3 ，也就是需要3步推理 + 1步验证
Step 1: [system, question, step1_prompt] -> THOUGHT 0
Step 2: [system, question, THOUGHT 0, reason_img_0, step2_prompt] -> THOUGHT 1
Step 3: [system, question, THOUGHT 0, reason_img_0, THOUGHT 1, reason_img_1, step3_prompt] -> THOUGHT 2
Verification step: [system, question, THOUGHT 0, reason_img_0, THOUGHT 1, reason_img_1, THOUGHT 2, reason_img_2, final_prompt] -> THOUGHT 3
CoT: [THOUGHT 0, reason_img_0, THOUGHT 1, reason_img_1, THOUGHT 2, reason_img_2, THOUGHT 3]


两种 step prompt 的方式：
1. 在 step prompt 中让 vlm 模型进行 predict ，也就是执行这个 action 后会看到什么；这实际上是在对后续 image 的 generation 过程进行 text 约束
但是这实际上并非我们想要的，因为
    1. 如果 text 出错会误导模型；
    2. 人类并非先进行 text reasoning ，再根据 text 生成 image ，而是直接预测 action 后的下一个 state
2. 在 step prompt 中只让 vlm 模型 predict 下一个 action 但是禁止它想象/描述下一个 state ，最终 umm 模型需要学会只根据 action 和当前 image 输出预测下一个 output image

可以做一组对比试验
"""





TASK1_SYSTEM_PROMPT = """You are an expert in 3D spatial reasoning.
Your goal is to perform a mental rotation of a camera around a static object.
You must present your entire analysis as a coherent, multi-turn monologue that reads as a single, independent thought process.

**The Scenario:**
- You are orbiting a STATIC object. The object remains fixed; only your perspective changes.

**Environmental Cues:**
- **Ground Truth:** Pay meticulous attention to the **ground plane**. Reflections, shadows, and floor textures are your primary anchors. Because the object is static, these environmental features shift predictably with your movement and are the key to distinguishing between similar angles.

**Crucial Instructions:**
- **The "Cheat" Mechanism:** You will be guided by the true final view (the target state), but your response must **NEVER** reveal that you saw this image. You must write as if you are deducing the necessary action based on your spatial goals.

**Style & Tone Requirements:**
- **Narrative Flow:** Maintain a professional, analytical, and fluid monologue. 
- **Linguistic Variety:** Avoid repetitive opening phrases (e.g., do not start every step with "Now I will..."). Use diverse transitions to reflect a natural thought process.
- **Spatial Logic:** Every movement must be justified by the visual transformation of the scene (e.g., "As the shadow stretches toward the left, it indicates I am moving clockwise").
"""


TASK1_STEP_GENERATION_PROMPT = """
**Internal Context (The "Cheat Sheet" - DO NOT REVEAL):**
- **Current Status:** You are at {current_angle_so_far} degrees.
- **Target view:** {final_img_abs_path}
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
Write the mental instruction to perform this rotation.

**Reasoning Logic (Gap Analysis -> Action Derivation):**
1.  **Analyze the Gap:** Compare the Previous View (history) with final view.
    - *Internal Thought:* "In the current view, the purple leaf is on the Left. **Also, the floor reflection of the leaf is elongated towards the right.** In the final view, the leaf is Center **and the reflection is directly beneath it**."
    - **Constraint:** You MUST mention at least one environmental detail (e.g., ground reflection, shadow position, or background marker) in your comparison.
2.  **Derive the Action:** Explain what movement is needed to close this gap.
    - *Output:* "To bring the purple leaf to the Center **and align the reflection**, I need the view to shift Left..."
3.  **Conclude:** State the decision to perform the action.

**Crucial Constraints:**
- **Act Independent:** Do NOT mention "The provided image" or "The target view". Instead, frame the target view as your intention.
- **Focus on "Why":** Do not just predict the result. Explain **why** this specific rotation is the only logical move.
- **Stop** immediately after the decision.
- DO NOT use <think> tag or THOUGHT tag, output directly.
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
Your goal is to reconstruct the precise temporal order of scrambled camera views by simulating a continuous orbital journey.

**The Scenario:**
- You are orbiting a STATIC object. The object remains fixed; only your perspective changes.
- You have four **Candidate Images** (labeled 1, 2, 3, 4) with unknown chronological order.
- Your journey involves moving step-by-step and identifying when your current perspective aligns with one of these candidates.

**Crucial Instructions:**
- **The "Cheat" Mechanism:** You will be guided by the true next view (the target state), but your response must **NEVER** reveal that you saw this image. You must write as if you are deducing the necessary action based on your spatial goals.

**Environmental Cues:**
- **Ground Truth:** Pay meticulous attention to the **ground plane**. Reflections, shadows, and floor textures are your primary anchors. Because the object is static, these environmental features shift predictably with your movement and are the key to distinguishing between similar angles.

**Style & Tone Requirements:**
- **Narrative Flow:** Maintain a professional, analytical, and fluid monologue. 
- **Linguistic Variety:** Avoid repetitive opening phrases (e.g., do not start every step with "Now I will..."). Use diverse transitions to reflect a natural thought process.
- **Spatial Logic:** Every movement must be justified by the visual transformation of the scene (e.g., "As the shadow stretches toward the left, it indicates I am moving clockwise").
"""




# Task 3 Step Generation: 包含两种情况（普通旋转 vs 发现关键帧）
TASK3_STEP_GENERATION_PROMPT = """
**Internal Context (For Reasoning Guidance - DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees.
- **Current View Identity:** {match_status_hint}
- **True Next View:** {target_view}.
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
Synthesize a reasoning step that justifies the transition from the current state to the next.

**Reasoning Logic:**
1. **Perspective Assessment:** Evaluate the current view. If the 'Internal Context' indicates a match, describe the visual evidence (features, alignment, shadows) that confirms this is Candidate Image [X]. If not, treat it as a transitional phase.
2. **Gap Analysis:** Compare your current perspective with the 'True Next View'. Observe how the object's orientation and the ground reflections must change to reach that target.
3. **Action Derivation:** Determine the necessary orbital direction and magnitude to bridge the gap. Explain how this movement will shift the visual landmarks.

**Crucial Constraints:**
- **Organic Discovery:** Write as if you are discovering the matches in real-time. Never mention "hints," "targets," or "provided data."
- **Dynamic Phrasing:** Vary your sentence structures. Do not use a fixed template for "Identity Check" or "Action." Use phrases like "This perspective aligns perfectly with..." or "The current layout suggests..." or "To get a better look at the rear profile, I need to..."
- **No Meta-Talk:** Do not use <think> tags or internal labels. Output the monologue directly.
"""





# Task 3 Final Verification: 总结排序并选出选项
TASK3_FINAL_VERIFICATION_PROMPT = """
**Context:**
- Trajectory complete.
- **Final View:** <image_start>[{final_img_abs_path}]<image_end>
- **Final View Identity:** {match_status_hint}
- **Correct Sequence:** {correct_sequence_str}
- **Correct Option:** {correct_label}

**Your Task:**
Provide a final synthesis of your orbital journey and state the resulting sequence.

**Guide:**
1. **Final Confirmation:** Perform a final visual check on your current state to lock in the last identified candidate.
2. **Journey Synthesis:** Briefly summarize the chronological journey. Instead of saying "The trajectory is complete," use varied concluding remarks like "Having circled the object entirely..." or "With all perspectives accounted for..." or "The spatial puzzle is now resolved."
3. **Sequence Retracing:** Recapitulate the order in which the Candidate Images appeared during the orbit (e.g., "Starting from the reference point, I first encountered Image 3, then transitioned past Image 1...").
4. **Final Selection:** Conclude with the correct option label.

**Constraints:**
- Use a continuous, narrative paragraph style. No bullet points.
- Ensure the tone is conclusive and confident.
"""



TASK4_SYSTEM_PROMPT = """You are an expert in 3D spatial reasoning and visual keypoint tracking.
Your goal is to track a specific physical point on a static object as the camera orbits around it.

**The Scenario:**
- You are orbiting a STATIC object. The object remains fixed; only your perspective changes.
- A labeled point (e.g., Point A) is "anchored" to a specific physical spot on the object's surface. Even as the perspective changes, its position relative to the object's local features (spots, textures, edges, or nearby ArUco markers) remains constant.

**Environmental Cues:**
- **Ground Truth:** Pay meticulous attention to the **ground plane**. Reflections, shadows, and floor textures are your primary anchors. Because the object is static, these environmental features shift predictably with your movement and are the key to distinguishing between similar angles.

**Crucial Instructions:**
- **The "Cheat" Mechanism:** You will be shown intermediate frames where points are already labeled (A, B, C...). You must use these labels to "confirm" your tracking, but your monologue must sound like you are deducing the point's location based on visual landmarks (e.g., "Point A stays right next to that dark brown cluster").

**Style & Tone Requirements:**
- **Narrative Flow:** Maintain a professional, analytical, and fluid monologue. 
- **Linguistic Variety:** Avoid repetitive opening phrases (e.g., do not start every step with "Now I will..."). Use diverse transitions to reflect a natural thought process.
- **Spatial Logic:** Every movement must be justified by the visual transformation of the scene (e.g., "As the shadow stretches toward the left, it indicates I am moving clockwise").
"""


TASK4_STEP_GENERATION_PROMPT = """
**Internal Context (The "Cheat Sheet" - DO NOT REVEAL):**
- **Current Status:** You are at {current_angle_so_far} degrees.
- **Target view:** {target_view}
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
Write the reasoning step that:
1.  Anchors the current visible points to the object's surface features.
2.  Justifies the next action based on the gap between Current View and Target View.

**Reasoning Logic (Anchor -> Gap Analysis -> Action Derivation):**
1.  **Anchor Current State:** Look at the Current View. Describe the positions of **ALL visible points** relative to the object's surface features.
    - *Internal Thought:* "In this current view, Point A is near the stem, Point B is on the upper curve, and Point C is near the dark spot at the bottom. They form a specific constellation on the surface."
2.  **Analyze the Gap:** Now, compare the Current View with the Target View. Look for changes in perspective, background, or occlusion.
    - *Internal Thought:* "I need to reach the target state. **Comparing the two views, I notice the ArUco marker in the background has shifted to the [Left/Right], and the texture near Point A is becoming more visible/occluded.**"
    - **Constraint:** You MUST mention environmental cues (background markers, floor patterns) or perspective shifts to justify the movement.
3.  **Derive the Action:** Explain what movement is needed to close this gap.
    - *Output:* "To shift the perspective so that the side features rotate into view... **and the background markers align with the target**, I must orbit..."
4.  **Conclude:** State the decision to perform the action.

**Crucial Constraints:**
- **Act Independent:** Do NOT mention "The provided next image...". Frame the Micro-Goal as your intention.
- **Holistic Tracking:** Do not focus on just one point; ensure the relative positions of all points remain consistent with the object's rigid body.
- **Focus on "Why":** Do not just predict the result. Explain **why** this specific rotation is the only logical move.
- **Stop** immediately after the decision.
- DO NOT use <think> tag or THOUGHT tag, output directly.
"""



TASK4_FINAL_VERIFICATION_PROMPT = """
**Context:**
- **Final Tracked State (Your Mental Result):** <image_start>[{final_source_abs_path}]<image_end> (This image contains points labeled with **Letters** like A, B, C...).
- **Candidate Options (Target Image):** <image_start>[{final_target_abs_path}]<image_end> (This image contains points labeled with **Numbers** like 1, 2, 3...).
- **Correct Match:** Point {query_point_source_label} corresponds to Point {correct_target_label}
- **Correct Answer:** {correct_option}

**Your Task:**
Write the final conclusion that answers the specific Question based on your tracking.

**Guide:**
1.  **Final Localization (Tracked State):** "Rotation complete. Let's examine the Final Tracked State." Describe the physical location of **ALL** visible points (A, B, C, etc.) on the object's surface features.
    - *Example:* "Point A is clearly located at the tip, while Point B is near the brown spot..."
2.  **Visual Comparison (Cross-Referencing):** Now, look at the Candidate Options image (with Numbers). Compare the geometric arrangement and surface features of the Numbered points against your Tracked Letter points.
    - *Example:* "Looking at the candidate image, Point 1 is at the tip (matching A), and Point 2 is near the brown spot (matching B)..."
3.  **Elimination & Matching:** Explicitly map the letters to the numbers based on these visual features.
    - *Example:* "Therefore, Point A corresponds to Point 1, Point B corresponds to Point 2..."
4.  **Final Answer:** Answer the specific **Question** provided in the context.
    - *Example:* "The question asks for the correspondent of Point A. Based on the match, the correct option is..."

**Constraints:**
- Use a continuous, narrative paragraph style. No bullet points.
- Ensure the tone is conclusive and confident.
- Ensure you explicitly mention why the correct option matches the specific feature of the tracked point.
"""

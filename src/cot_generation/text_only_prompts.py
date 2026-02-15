# src/cot_generation/text_only_prompts.py

"""
Text-Only CoT Prompts

Text-only CoT generation: the model sees ONLY the question images (starting view + option images),
with NO intermediate frames. It generates the entire reasoning chain in a single LLM call using
purely textual spatial reasoning.

Two modes:
- with_cheat: Oracle information (rotation angles, direction, correct answer) is provided in the prompt.
  The model uses this to generate a "guided" reasoning chain.
- no_cheat: No oracle information. The model must reason purely from the visual content.

Reference: VST paper's RT-CoT (Reasoning Trace Chain-of-Thought) approach.
"""


# =============================================================================
#  Task 1: Camera View Prediction — Text-Only Prompts
# =============================================================================

TEXT_ONLY_TASK1_SYSTEM_PROMPT = """You are an expert in 3D spatial reasoning.
Your task is to reason about how a camera view changes as it orbits a static object, using ONLY text-based spatial reasoning.

**The Scenario:**
- A camera is orbiting a STATIC object. The object remains fixed; only the camera perspective changes.
- You are given a starting view and several candidate views (options). You must determine which candidate view corresponds to the result of the described camera rotation.

**Your Approach (Text-Only Mental Simulation):**
1. **Scene Reconstruction:** From the starting image, describe the object's 3D layout — its orientation, visible features, the ground plane (shadows, reflections, textures), and background elements.
2. **Mental Rotation:** Mentally simulate the described rotation step by step. Reason about which features would come into view, which would disappear, how shadows and reflections would shift.
3. **Option Matching:** Compare your mental prediction with each candidate option image and select the best match.

**Style Requirements:**
- Write as a single coherent reasoning process — a continuous analytical monologue.
- Ground every inference in specific visual evidence (features, textures, shadows, spatial relationships).
- DO NOT use bullet points. Write in natural paragraphs.
- DO NOT use <think> tags. Output your reasoning directly.
"""

TEXT_ONLY_TASK1_PROMPT_WITH_CHEAT = """
**Internal Context (DO NOT REVEAL):**
- **Total Rotation:** {total_rotation_degrees} degrees {rotation_direction}.
- **Number of Steps:** {num_steps} steps of rotation.
- **Step Details:** {chain_summary}
- **Correct Answer:** {correct_label}

**Your Task:**
Look at the question and its images carefully. Then write a complete text-only reasoning chain that:

1. **Reconstructs the Scene:** From the starting view, describe the object's spatial layout — its orientation, key visible features, ground-plane cues (shadows, reflections, floor patterns), and any background elements.

2. **Simulates the Rotation:** Walk through the rotation mentally. For each step, reason about:
   - What features would shift and in which direction
   - What new aspects of the object would become visible
   - How shadows, reflections, and background elements would change
   - Use environmental cues to anchor your reasoning

3. **Matches to an Option:** After completing the mental rotation, describe what the final view should look like and match it to the correct option. Explain why this option matches and why others don't.

**Constraints:**
- Your output must be PURE TEXT. Do not reference any intermediate images.
- Write as if you are reasoning independently — do NOT mention "internal context," "correct answer," or "cheat."
- Focus on the "why" — justify each rotation step with visual evidence.
- Conclude with your answer selection.
"""

TEXT_ONLY_TASK1_PROMPT_NO_CHEAT = """
**Your Task:**
Look at the question and its images carefully. Then write a complete text-only reasoning chain that:

1. **Reconstructs the Scene:** From the starting view, describe the object's spatial layout — its orientation, key visible features, ground-plane cues (shadows, reflections, floor patterns), and any background elements.

2. **Simulates the Rotation:** Based on the rotation described in the question, walk through it mentally. For each conceptual step, reason about:
   - What features would shift and in which direction
   - What new aspects of the object would become visible
   - How shadows, reflections, and background elements would change
   - Use environmental cues to anchor your reasoning

3. **Matches to an Option:** After completing the mental rotation, describe what the final view should look like and compare it against each candidate option. Select the best match and explain why.

**Constraints:**
- Ground every inference in specific visual evidence from the starting image and option images.
- Focus on spatial logic — justify each step with visual evidence.
- Conclude with your answer selection.
"""


# =============================================================================
#  Task 3: Camera View Ordering — Text-Only Prompts
# =============================================================================

TEXT_ONLY_TASK3_SYSTEM_PROMPT = """You are an expert in 3D spatial reasoning and visual sequencing.
Your task is to reconstruct the chronological order of scrambled camera views by performing a text-based mental simulation of an orbital path around a static object.

**The Scenario:**
- A camera orbits a STATIC object. The object remains fixed; only the camera perspective changes.
- You are given a starting view and several candidate images in scrambled order. You must determine the correct chronological sequence by mentally simulating the orbital trajectory.

**Your Approach (Text-Only Mental Simulation):**
1. **Scene Reconstruction:** From the starting image, build a mental 3D model of the scene — the object's shape, orientation, visible features, ground-plane cues, and background.
2. **Mental Orbit:** Simulate the camera's orbital path step by step through text reasoning. At each stage, reason about what the view would look like and check if it matches any candidate image.
3. **Sequence Assembly:** As you identify matches along your mental orbit, assemble the chronological sequence.

**Style Requirements:**
- Write as a continuous analytical monologue.
- Ground every inference in specific visual evidence.
- DO NOT use bullet points. Write in natural paragraphs.
- DO NOT use <think> tags. Output your reasoning directly.
"""

TEXT_ONLY_TASK3_PROMPT_WITH_CHEAT = """
**Internal Context (DO NOT REVEAL):**
- **Total Rotation:** {total_rotation_degrees} degrees {rotation_direction}.
- **Number of Steps:** {num_steps} steps of rotation.
- **Step Details:** {chain_summary}
- **Key Frame Matches:** {keyframe_summary}
- **Correct Sequence:** {correct_sequence_str}
- **Correct Answer:** {correct_label}

**Your Task:**
Look at the question and its images carefully. Then write a complete text-only reasoning chain that:

1. **Reconstructs the Scene:** From the starting view, describe the object's spatial layout — orientation, visible features, shadows, reflections, floor patterns, and background.

2. **Simulates the Orbital Path:** Walk through the orbit mentally, step by step. At each stage:
   - Describe what features would be visible from this angle
   - Check if the current mental view matches any of the candidate images
   - When a match is found, explain the visual evidence that confirms it
   - Continue orbiting to find the next match

3. **Assembles the Sequence:** Compile the chronological order based on when you encountered each candidate image during your mental orbit. Select the correct option.

**Constraints:**
- Your output must be PURE TEXT. Do not reference any intermediate images.
- Write as if discovering matches through your own reasoning — do NOT mention "internal context," "correct answer," or "cheat."
- Every match must be justified with specific visual evidence.
- Conclude with the sequence and your answer selection.
"""

TEXT_ONLY_TASK3_PROMPT_NO_CHEAT = """
**Your Task:**
Look at the question and its images carefully. Then write a complete text-only reasoning chain that:

1. **Reconstructs the Scene:** From the starting view, describe the object's spatial layout — orientation, visible features, shadows, reflections, floor patterns, and background.

2. **Simulates the Orbital Path:** Based on the rotation described in the question, walk through the orbit mentally. At each stage:
   - Describe what features would be visible from this angle
   - Check if the current mental view matches any of the candidate images
   - When a match is found, explain the visual evidence that confirms it
   - Continue orbiting to find the next match

3. **Assembles the Sequence:** Compile the chronological order based on when you encountered each candidate image during your mental orbit. Compare against the options and select the best match.

**Constraints:**
- Ground every match in specific visual evidence from the starting and candidate images.
- Conclude with the sequence and your answer selection.
"""


# =============================================================================
#  Task 4: Keypoint Matching — Text-Only Prompts
# =============================================================================

TEXT_ONLY_TASK4_SYSTEM_PROMPT = """You are an expert in 3D spatial reasoning and visual keypoint tracking.
Your task is to track labeled keypoints on a static object as the camera perspective changes, using ONLY text-based spatial reasoning.

**The Scenario:**
- A camera is orbiting a STATIC object. The object remains fixed; only the camera perspective changes.
- Labeled keypoints (A, B, C...) are anchored to specific physical locations on the object's surface.
- You must determine which numbered point (1, 2, 3...) in a target view corresponds to a specific lettered point from the source view.

**Your Approach (Text-Only Mental Simulation):**
1. **Feature Anchoring:** For each labeled point, identify the specific surface feature it's attached to (texture, edge, color boundary, bump, etc.).
2. **Mental Rotation:** Simulate the perspective change mentally. Reason about how each surface feature would appear from the new angle — which features become more/less visible, how their relative positions shift.
3. **Cross-View Matching:** In the target view, find the numbered points that sit on the same surface features as the lettered points.

**Style Requirements:**
- Write as a continuous analytical monologue.
- Ground every inference in specific surface features and spatial relationships.
- DO NOT use bullet points. Write in natural paragraphs.
- DO NOT use <think> tags. Output your reasoning directly.
"""

TEXT_ONLY_TASK4_PROMPT_WITH_CHEAT = """
**Internal Context (DO NOT REVEAL):**
- **Total Rotation:** {total_rotation_degrees} degrees {rotation_direction}.
- **Number of Steps:** {num_steps} steps of rotation.
- **Step Details:** {chain_summary}
- **Query Point:** {query_point_source_label}
- **Correct Match:** Point {query_point_source_label} = Point {correct_target_label}
- **Correct Answer:** {correct_option}

**Your Task:**
Look at the question and its images carefully. Then write a complete text-only reasoning chain that:

1. **Anchors Keypoints:** Examine the source image with labeled points (A, B, C...). For each point, describe the specific surface feature it sits on — the texture, edge, color, or nearby landmark that uniquely identifies its physical location.

2. **Simulates the Perspective Change:** Walk through the rotation mentally. For each step, reason about:
   - How the visible surface area changes
   - Which features rotate into/out of view
   - How the relative spatial arrangement of the points transforms
   - Use environmental cues (shadows, background) to track the rotation

3. **Matches Across Views:** Examine the target image with numbered points (1, 2, 3...). For each numbered point, identify its surface feature and match it to the corresponding lettered point. Answer the specific question.

**Constraints:**
- Your output must be PURE TEXT. Do not reference any intermediate images.
- Write as if reasoning independently — do NOT mention "internal context," "correct answer," or "cheat."
- Every match must be justified by surface feature correspondence.
- Conclude with your answer.
"""

TEXT_ONLY_TASK4_PROMPT_NO_CHEAT = """
**Your Task:**
Look at the question and its images carefully. Then write a complete text-only reasoning chain that:

1. **Anchors Keypoints:** Examine the source image with labeled points (A, B, C...). For each point, describe the specific surface feature it sits on — the texture, edge, color, or nearby landmark that uniquely identifies its physical location.

2. **Simulates the Perspective Change:** Based on the camera movement described in the question, mentally simulate the rotation. Reason about:
   - How the visible surface area changes
   - Which features rotate into/out of view
   - How the relative spatial arrangement of the points transforms
   - Use environmental cues (shadows, background) to track the rotation

3. **Matches Across Views:** Examine the target image with numbered points (1, 2, 3...). For each numbered point, identify its surface feature and match it to the corresponding lettered point. Answer the specific question.

**Constraints:**
- Ground every match in specific surface features visible in both views.
- Conclude with your answer.
"""


# =============================================================================
#  Prompt Registry: Maps task_type to prompt sets
# =============================================================================

TEXT_ONLY_PROMPT_REGISTRY = {
    "camera_view_prediction": {
        "system": TEXT_ONLY_TASK1_SYSTEM_PROMPT,
        "with_cheat": TEXT_ONLY_TASK1_PROMPT_WITH_CHEAT,
        "no_cheat": TEXT_ONLY_TASK1_PROMPT_NO_CHEAT,
    },
    "camera_view_ordering": {
        "system": TEXT_ONLY_TASK3_SYSTEM_PROMPT,
        "with_cheat": TEXT_ONLY_TASK3_PROMPT_WITH_CHEAT,
        "no_cheat": TEXT_ONLY_TASK3_PROMPT_NO_CHEAT,
    },
    "keypoint_matching": {
        "system": TEXT_ONLY_TASK4_SYSTEM_PROMPT,
        "with_cheat": TEXT_ONLY_TASK4_PROMPT_WITH_CHEAT,
        "no_cheat": TEXT_ONLY_TASK4_PROMPT_NO_CHEAT,
    },
}


def get_text_only_prompts(task_type, no_cheat=False):
    """
    Get text-only prompt set for a task.

    Args:
        task_type: "camera_view_prediction" / "camera_view_ordering" / "keypoint_matching"
        no_cheat: Whether to exclude oracle information from the prompt

    Returns:
        dict: {"system": ..., "user_template": ...}
    """
    prompts = TEXT_ONLY_PROMPT_REGISTRY.get(task_type)
    if not prompts:
        raise ValueError(f"Unknown task type for text-only prompts: {task_type}")

    return {
        "system": prompts["system"],
        "user_template": prompts["no_cheat"] if no_cheat else prompts["with_cheat"],
    }

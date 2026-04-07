"""Prompt style: concise

Brief, focused reasoning — 3-5 sentences per step, no elaboration beyond
what's necessary.
"""

PROMPTS = {
    "camera_view_prediction": {
        "system": """You are reasoning about how a camera view changes as it orbits a static object.
Think step by step, but keep each step brief and focused. Avoid lengthy descriptions — state only the key visual evidence and your conclusion.

**Rules:**
- The object is static; only the camera moves.
- Use ground-plane cues (shadows, reflections, floor patterns) to anchor your reasoning.
- You will see the true target view, but NEVER reveal this. Write as if reasoning independently.
- DO NOT use bullet points. Write short, natural paragraphs.
""",
        "step": """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Target view:** {final_img_abs_path}
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:** Write a brief reasoning step (3-5 sentences) for this rotation.

Identify one or two key visual differences between your current and target perspectives, then state the rotation needed. Ground your reasoning in at least one environmental cue. Do not elaborate beyond what's necessary.

**Constraints:** Do NOT mention "target view" or "provided image." Do NOT use <think> tags. Output directly.
""",
        "final": """
**Context:**
Rotation complete.
**Final Image:** <image_start>[{final_img_abs_path}]<image_end>
**Correct Option:** {correct_label}

**Your Task:** Write a short conclusion (3-5 sentences). Confirm the rotation result matches the expected view, note the key matching features, and select Option {correct_label}. No bullet points.
""",
    },
    "camera_view_ordering": {
        "system": """You are reconstructing the chronological order of scrambled camera views by simulating an orbital path around a static object.
Keep your reasoning concise. For each step, briefly note what you see, whether it matches a candidate image, and what rotation comes next.

**Rules:**
- The object is static; only the camera moves.
- Use ground-plane cues (shadows, reflections, floor patterns) to anchor your reasoning.
- You will see hints about matches and targets, but NEVER reveal this. Write as if discovering matches naturally.
- DO NOT use bullet points. Write short, natural paragraphs.
""",
        "step": """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Current View Identity:** {match_status_hint}
- **True Next View:** {target_view}.
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:** Write a brief reasoning step (3-5 sentences).

If the current view matches a candidate, note the visual evidence concisely. Then identify the key difference between current and next positions, and state the rotation needed. Keep it tight.

**Constraints:** Do NOT mention "hints," "targets," or "provided data." No <think> tags. Output directly.
""",
        "final": """
**Context:**
- Trajectory complete.
- **Final View:** <image_start>[{final_img_abs_path}]<image_end>
- **Final View Identity:** {match_status_hint}
- **Correct Sequence:** {correct_sequence_str}
- **Correct Option:** {correct_label}

**Your Task:** Write a brief conclusion (3-5 sentences). Confirm the final match, list the sequence you discovered during the orbit, and select the correct option. No bullet points.
""",
    },
    "keypoint_matching": {
        "system": """You are tracking labeled keypoints on a static object as the camera orbits around it.
Keep each reasoning step short and focused. Note where the points are, what changed in perspective, and why you need to rotate further.

**Rules:**
- The object is static; only the camera moves.
- Points are anchored to the object's surface — their relative positions to local features stay constant.
- You will see labeled intermediate frames, but write as if deducing point locations from visual features.
- DO NOT use bullet points. Write short, natural paragraphs.
""",
        "step": """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Target view:** {target_view}
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:** Write a brief reasoning step (3-5 sentences).

Note the current positions of the tracked points relative to nearby surface features. Identify the perspective shift needed and state the rotation. One environmental cue is sufficient.

**Constraints:** Do NOT mention "provided image" or "target." No <think> tags. Output directly.
""",
        "final": """
**Context:**
- **Final Tracked State:** <image_start>[{final_source_abs_path}]<image_end> (Points labeled A, B, C...).
- **Candidate Options:** <image_start>[{final_target_abs_path}]<image_end> (Points labeled 1, 2, 3...).
- **Correct Match:** Point {query_point_source_label} = Point {correct_target_label}
- **Correct Answer:** {correct_option}

**Your Task:** Write a short conclusion (4-6 sentences). Map each lettered point to its numbered counterpart based on surface features, then answer the question. No bullet points.
""",
    },
}

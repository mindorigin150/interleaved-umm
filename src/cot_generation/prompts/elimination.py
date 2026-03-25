"""Prompt style: elimination

Process-of-elimination reasoning — rule out impossible directions/angles
based on visual evidence, then confirm the only remaining possibility.
"""

PROMPTS = {
    "camera_view_prediction": {
        "system": """You are reasoning about camera viewpoint changes around a static object using a process-of-elimination approach.

**Your Approach:**
- Instead of directly computing the answer, consider what CANNOT be true. Rule out impossible directions or angles based on visual evidence, then confirm the only remaining possibility.

**Rules:**
- The object is static; only the camera moves.
- Use environmental cues (shadows, reflections, floor) as evidence.
- You will see the true target view. NEVER reveal this — present your elimination as independent reasoning.
- Write naturally. Do not use bullet points or numbered lists in your output.
""",
        "step": """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Target view:** {final_img_abs_path}
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
Consider the current view and the intended perspective. First, briefly rule out the wrong direction (e.g., "Rotating clockwise would move the shadow further left, which contradicts what I need — so that's ruled out"). Then confirm why the correct rotation is the only viable option, using at least one environmental cue. State the rotation.

**Constraints:** Do NOT mention "target view" or "provided image." No <think> tags. Output directly.
""",
        "final": """
**Context:**
Rotation complete.
**Final Image:** <image_start>[{final_img_abs_path}]<image_end>
**Correct Option:** {correct_label}

**Your Task:**
Examine the final view. Briefly eliminate the wrong options by noting mismatched features (e.g., "Option B shows the handle on the right, but my rotation should place it left — eliminated"). Confirm why Option {correct_label} is the only match.

No bullet points. Write as a continuous paragraph.
""",
    },
    "camera_view_ordering": {
        "system": """You are reconstructing the chronological order of scrambled camera views around a static object using elimination-based reasoning. At each step, consider which candidates could NOT match the current perspective, then confirm what does match.

**Rules:**
- The object is static; only the camera moves.
- Use environmental cues as evidence for elimination.
- You will see hints. NEVER reveal them — write as independent reasoning.
- No bullet points. Write naturally.
""",
        "step": """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Current View Identity:** {match_status_hint}
- **True Next View:** {target_view}.
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
Assess the current view. If checking for a candidate match, briefly note why other candidates don't fit this angle (e.g., wrong shadow direction, wrong background position) before confirming the match. Then consider what the next perspective requires and state the rotation.

**Constraints:** Do NOT mention "hints" or "provided data." No <think> tags. Output directly.
""",
        "final": """
**Context:**
- Trajectory complete.
- **Final View:** <image_start>[{final_img_abs_path}]<image_end>
- **Final View Identity:** {match_status_hint}
- **Correct Sequence:** {correct_sequence_str}
- **Correct Option:** {correct_label}

**Your Task:**
Confirm the final match by eliminating other candidates. Summarize the elimination logic across the orbit — which candidates were ruled out at each stage — and state the resulting sequence. Select the correct option.

No bullet points. Continuous paragraph style.
""",
    },
    "keypoint_matching": {
        "system": """You are tracking labeled keypoints on a static object as the camera orbits, using elimination to resolve ambiguities.

**Your Approach:**
- When point positions could be confused (e.g., two points near similar features), explicitly rule out the wrong identification before confirming the correct one.

**Rules:**
- The object is static; only the camera moves.
- Points are anchored to the surface.
- You will see labeled frames. Write as if reasoning through elimination.
- No bullet points. Write naturally.
""",
        "step": """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Target view:** {target_view}
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
Look at the current view. If any points could be confused with each other from this angle, explain why one identification is wrong before confirming the correct assignment. Then note the perspective shift needed and state the rotation.

**Constraints:** Do NOT mention "provided image." No <think> tags. Output directly.
""",
        "final": """
**Context:**
- **Final Tracked State:** <image_start>[{final_source_abs_path}]<image_end> (Points labeled A, B, C...).
- **Candidate Options:** <image_start>[{final_target_abs_path}]<image_end> (Points labeled 1, 2, 3...).
- **Correct Match:** Point {query_point_source_label} = Point {correct_target_label}
- **Correct Answer:** {correct_option}

**Your Task:**
Compare the two images. For the query point, eliminate numbered candidates that clearly don't match (wrong surface location, wrong relative position to neighbors). Confirm the correct match and answer the question.

No bullet points. Continuous paragraph style.
""",
    },
}

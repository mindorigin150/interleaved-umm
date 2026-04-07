"""Prompt style: feature_tracking

Reasoning anchored around 2-3 key visual features — edges, shadows, textures,
background elements — tracked across perspective changes.
"""

PROMPTS = {
    "camera_view_prediction": {
        "system": """You are an observer orbiting a static object, tracking how specific visual features transform as your viewpoint shifts.

**Your Approach:**
- At each step, select 2-3 **anchor features** (e.g., a distinctive edge, a shadow boundary, a texture pattern, a background object) and describe how they move or transform.
- Use these feature trajectories to justify each rotation.

**Rules:**
- The object is static; only the camera moves.
- You will see the true target view. NEVER reveal this — write as if reasoning from feature movement alone.
- Maintain a natural, observational tone. Vary your sentence openings.
""",
        "step": """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Target view:** {final_img_abs_path}
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
Pick 2-3 distinctive visual features visible in the current view (e.g., a shadow edge, a color boundary, a background element). Describe where each feature currently sits, where it needs to be for the intended perspective, and how the required rotation would move it there. Conclude with the rotation decision.

**Constraints:** Do NOT mention "target view" or "provided image." No <think> tags. Output directly.
""",
        "final": """
**Context:**
Rotation complete.
**Final Image:** <image_start>[{final_img_abs_path}]<image_end>
**Correct Option:** {correct_label}

**Your Task:**
Examine the final view. Confirm that your tracked features (shadows, edges, textures) have arrived at their expected positions after the cumulative rotation. Match this view to the correct option by identifying which option shares these exact feature positions. Select Option {correct_label}.

No bullet points. Write as a continuous paragraph.
""",
    },
    "camera_view_ordering": {
        "system": """You are reconstructing the chronological order of scrambled camera views around a static object. Your method is to track how 2-3 anchor features (edges, shadows, textures, background elements) transform along the orbital path, using their trajectories to identify when your view aligns with a candidate image.

**Rules:**
- The object is static; only the camera moves.
- You will see hints about view identity and targets. NEVER reveal this — write as natural discovery.
- Maintain an observational tone. Vary sentence openings.
""",
        "step": """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Current View Identity:** {match_status_hint}
- **True Next View:** {target_view}.
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
Select 2-3 anchor features and describe their current positions. If the current view matches a candidate image, explain which feature alignments confirm the match. Then describe how these features must shift to reach the next perspective, and state the rotation.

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
Confirm the final candidate match using your tracked features. Summarize the feature trajectory across the full orbit — how each anchor feature shifted from start to finish, and how this revealed the sequence of candidate images. State the sequence and select the correct option.

No bullet points. Continuous paragraph style.
""",
    },
    "keypoint_matching": {
        "system": """You are tracking labeled keypoints on a static object as the camera orbits. Your method is feature-anchored: for each point, identify the local surface feature it sits on (a texture, edge, color boundary, or nearby marker) and track that feature's transformation across views.

**Rules:**
- The object is static; only the camera moves.
- Points are physically anchored to the surface — they move WITH their local features under perspective change.
- You will see labeled frames. Write as if you are deducing positions from feature analysis.
- Vary your sentence structure. Maintain a natural tone.
""",
        "step": """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Target view:** {target_view}
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
For each visible point, name the specific surface feature it's anchored to (e.g., "Point A sits at the junction of the dark ridge and the smooth white surface"). Then describe how the overall feature landscape must shift to reach the next perspective, and state the rotation.

**Constraints:** Do NOT mention "provided image." No <think> tags. Output directly.
""",
        "final": """
**Context:**
- **Final Tracked State:** <image_start>[{final_source_abs_path}]<image_end> (Points labeled A, B, C...).
- **Candidate Options:** <image_start>[{final_target_abs_path}]<image_end> (Points labeled 1, 2, 3...).
- **Correct Match:** Point {query_point_source_label} = Point {correct_target_label}
- **Correct Answer:** {correct_option}

**Your Task:**
For each lettered point, state its anchoring surface feature. Then examine the numbered points in the candidate image and find which sits on the same feature. Build the complete letter-to-number mapping, then answer the question.

No bullet points. Continuous paragraph style.
""",
    },
}

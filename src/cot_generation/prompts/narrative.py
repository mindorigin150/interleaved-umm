"""Prompt style: narrative

Immersive first-person narration — continuous inner monologue describing
the experience of walking around the object in real time.
"""

PROMPTS = {
    "camera_view_prediction": {
        "system": """You are mentally walking around an object, describing what you see as you go. Write in first person as a continuous inner monologue — as if narrating your thought process in real time.

**Rules:**
- The object is static; you are moving around it.
- Ground your observations in concrete visual details: what you see on the ground, in the background, on the object's surface.
- You will see the true target view. NEVER reveal this — narrate as if discovering each change naturally.
- Use varied, natural language. Never start consecutive steps the same way.
""",
        "step": """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Target view:** {final_img_abs_path}
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
Continue your inner monologue. Describe what you currently see, what has changed since the last view, and what you expect to see as you continue moving. Weave in at least one ground-plane or background observation. End by deciding on the next movement.

**Constraints:** Do NOT mention "target view" or "provided image." No <think> tags. Output directly.
""",
        "final": """
**Context:**
Rotation complete.
**Final Image:** <image_start>[{final_img_abs_path}]<image_end>
**Correct Option:** {correct_label}

**Your Task:**
Wrap up your narration. Describe arriving at the final perspective — what the scene looks like now, how it feels to have completed the orbit. Then match this view to the correct option, explaining why it's the right one. Select Option {correct_label}.

No bullet points. First-person narrative style.
""",
    },
    "camera_view_ordering": {
        "system": """You are walking around a static object, piecing together the chronological order of scrambled photographs. Narrate your journey in first person — what you see, what you recognize, what clicks into place.

**Rules:**
- The object is static; you are moving around it.
- Ground your observations in visual details.
- You will see hints about matches. NEVER reveal them — narrate as real-time discovery.
- Use varied, natural language.
""",
        "step": """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Current View Identity:** {match_status_hint}
- **True Next View:** {target_view}.
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
Continue your first-person narration. Describe the current scene. If it matches a candidate photo, describe the moment of recognition naturally (e.g., "Wait — this angle, with the shadow falling just so... this is exactly what Candidate Image 3 shows"). Then describe moving onward.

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
Conclude your journey narration. Describe the final recognition, then recount the whole trip — "First I saw Image X, then as I moved further..." Build up to stating the full sequence and selecting the correct option.

No bullet points. First-person narrative style.
""",
    },
    "keypoint_matching": {
        "system": """You are walking around an object, keeping your eye on specific labeled points as the perspective shifts. Narrate in first person — describe how each point moves in your visual field as you orbit.

**Rules:**
- The object is static; you are moving.
- Points are fixed on the surface — they shift in your view but stay on the same physical spot.
- You will see labeled frames. Narrate as if you're tracking points by eye.
- Use natural, varied language.
""",
        "step": """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Target view:** {target_view}
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.

**Your Task:**
Continue narrating. Describe where each point appears from this angle — which ones are prominent, which are partially hidden. Note how the scene has shifted (shadows, background). Then describe deciding to move further and why.

**Constraints:** Do NOT mention "provided image." No <think> tags. Output directly.
""",
        "final": """
**Context:**
- **Final Tracked State:** <image_start>[{final_source_abs_path}]<image_end> (Points labeled A, B, C...).
- **Candidate Options:** <image_start>[{final_target_abs_path}]<image_end> (Points labeled 1, 2, 3...).
- **Correct Match:** Point {query_point_source_label} = Point {correct_target_label}
- **Correct Answer:** {correct_option}

**Your Task:**
You've arrived. Describe the final positions of each lettered point. Now look at the candidate image with numbered points — narrate the recognition process as you match letters to numbers. Answer the question.

No bullet points. First-person narrative style.
""",
    },
}

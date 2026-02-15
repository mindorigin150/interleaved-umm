# src/cot_generation/prompt_variants.py

"""
多风格 Prompt Variants

设计思路：
- 原始 prompts.py 保持不变（作为 variant "analytical" 的来源）
- 本文件定义额外的 variant，每个 variant 是一组 (system, step, final)
- generator 初始化时为每条数据随机选一套 variant
- 每个 variant 使用相同的 {placeholder}，确保与 handler 兼容

Variant 设计原则：
1. Internal Context 部分保持不变（模型需要知道角度、方向等 cheat 信息）
2. 改变的是"推理风格指令"——告诉模型以什么方式组织思路
3. 不同 variant 配不同的 max_tokens，控制输出长度多样性
4. system prompt 的 persona 和 tone 指令做差异化
"""

import random
from .prompts import (
    TASK1_SYSTEM_PROMPT, TASK1_STEP_GENERATION_PROMPT, TASK1_FINAL_VERIFICATION_PROMPT,
    TASK3_SYSTEM_PROMPT, TASK3_STEP_GENERATION_PROMPT, TASK3_FINAL_VERIFICATION_PROMPT,
    TASK4_SYSTEM_PROMPT, TASK4_STEP_GENERATION_PROMPT, TASK4_FINAL_VERIFICATION_PROMPT,
)


# =============================================================================
#  共享的 Internal Context 模板（所有 variant 复用，只改推理指令部分）
# =============================================================================

# Task1 / Task4 共用的 Internal Context header
_TASK1_INTERNAL_CONTEXT = """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Target view:** {final_img_abs_path}
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.
"""

_TASK3_INTERNAL_CONTEXT = """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Current View Identity:** {match_status_hint}
- **True Next View:** {target_view}.
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.
"""

_TASK4_INTERNAL_CONTEXT = """
**Internal Context (DO NOT REVEAL):**
- **Current Status:** {current_angle_so_far} degrees into the orbit.
- **Target view:** {target_view}
- **Required Action:** Orbit **{step_degrees} degrees {step_direction}**.
"""


# =============================================================================
#  Variant 1: "concise" — 简洁直接，少废话
# =============================================================================

TASK1_SYSTEM_PROMPT_CONCISE = """You are reasoning about how a camera view changes as it orbits a static object.
Think step by step, but keep each step brief and focused. Avoid lengthy descriptions — state only the key visual evidence and your conclusion.

**Rules:**
- The object is static; only the camera moves.
- Use ground-plane cues (shadows, reflections, floor patterns) to anchor your reasoning.
- You will see the true target view, but NEVER reveal this. Write as if reasoning independently.
- DO NOT use bullet points. Write short, natural paragraphs.
"""

TASK1_STEP_PROMPT_CONCISE = _TASK1_INTERNAL_CONTEXT + """
**Your Task:** Write a brief reasoning step (3-5 sentences) for this rotation.

Identify one or two key visual differences between your current and target perspectives, then state the rotation needed. Ground your reasoning in at least one environmental cue. Do not elaborate beyond what's necessary.

**Constraints:** Do NOT mention "target view" or "provided image." Do NOT use <think> tags. Output directly.
"""

TASK1_FINAL_PROMPT_CONCISE = """
**Context:**
Rotation complete.
**Final Image:** <image_start>[{final_img_abs_path}]<image_end>
**Correct Option:** {correct_label}

**Your Task:** Write a short conclusion (3-5 sentences). Confirm the rotation result matches the expected view, note the key matching features, and select Option {correct_label}. No bullet points.
"""


TASK3_SYSTEM_PROMPT_CONCISE = """You are reconstructing the chronological order of scrambled camera views by simulating an orbital path around a static object.
Keep your reasoning concise. For each step, briefly note what you see, whether it matches a candidate image, and what rotation comes next.

**Rules:**
- The object is static; only the camera moves.
- Use ground-plane cues (shadows, reflections, floor patterns) to anchor your reasoning.
- You will see hints about matches and targets, but NEVER reveal this. Write as if discovering matches naturally.
- DO NOT use bullet points. Write short, natural paragraphs.
"""

TASK3_STEP_PROMPT_CONCISE = _TASK3_INTERNAL_CONTEXT + """
**Your Task:** Write a brief reasoning step (3-5 sentences).

If the current view matches a candidate, note the visual evidence concisely. Then identify the key difference between current and next positions, and state the rotation needed. Keep it tight.

**Constraints:** Do NOT mention "hints," "targets," or "provided data." No <think> tags. Output directly.
"""

TASK3_FINAL_PROMPT_CONCISE = """
**Context:**
- Trajectory complete.
- **Final View:** <image_start>[{final_img_abs_path}]<image_end>
- **Final View Identity:** {match_status_hint}
- **Correct Sequence:** {correct_sequence_str}
- **Correct Option:** {correct_label}

**Your Task:** Write a brief conclusion (3-5 sentences). Confirm the final match, list the sequence you discovered during the orbit, and select the correct option. No bullet points.
"""


TASK4_SYSTEM_PROMPT_CONCISE = """You are tracking labeled keypoints on a static object as the camera orbits around it.
Keep each reasoning step short and focused. Note where the points are, what changed in perspective, and why you need to rotate further.

**Rules:**
- The object is static; only the camera moves.
- Points are anchored to the object's surface — their relative positions to local features stay constant.
- You will see labeled intermediate frames, but write as if deducing point locations from visual features.
- DO NOT use bullet points. Write short, natural paragraphs.
"""

TASK4_STEP_PROMPT_CONCISE = _TASK4_INTERNAL_CONTEXT + """
**Your Task:** Write a brief reasoning step (3-5 sentences).

Note the current positions of the tracked points relative to nearby surface features. Identify the perspective shift needed and state the rotation. One environmental cue is sufficient.

**Constraints:** Do NOT mention "provided image" or "target." No <think> tags. Output directly.
"""

TASK4_FINAL_PROMPT_CONCISE = """
**Context:**
- **Final Tracked State:** <image_start>[{final_source_abs_path}]<image_end> (Points labeled A, B, C...).
- **Candidate Options:** <image_start>[{final_target_abs_path}]<image_end> (Points labeled 1, 2, 3...).
- **Correct Match:** Point {query_point_source_label} = Point {correct_target_label}
- **Correct Answer:** {correct_option}

**Your Task:** Write a short conclusion (4-6 sentences). Map each lettered point to its numbered counterpart based on surface features, then answer the question. No bullet points.
"""


# =============================================================================
#  Variant 2: "feature_tracking" — 围绕 2-3 个关键特征展开
# =============================================================================

TASK1_SYSTEM_PROMPT_FEATURE = """You are an observer orbiting a static object, tracking how specific visual features transform as your viewpoint shifts.

**Your Approach:**
- At each step, select 2-3 **anchor features** (e.g., a distinctive edge, a shadow boundary, a texture pattern, a background object) and describe how they move or transform.
- Use these feature trajectories to justify each rotation.

**Rules:**
- The object is static; only the camera moves.
- You will see the true target view. NEVER reveal this — write as if reasoning from feature movement alone.
- Maintain a natural, observational tone. Vary your sentence openings.
"""

TASK1_STEP_PROMPT_FEATURE = _TASK1_INTERNAL_CONTEXT + """
**Your Task:**
Pick 2-3 distinctive visual features visible in the current view (e.g., a shadow edge, a color boundary, a background element). Describe where each feature currently sits, where it needs to be for the intended perspective, and how the required rotation would move it there. Conclude with the rotation decision.

**Constraints:** Do NOT mention "target view" or "provided image." No <think> tags. Output directly.
"""

TASK1_FINAL_PROMPT_FEATURE = """
**Context:**
Rotation complete.
**Final Image:** <image_start>[{final_img_abs_path}]<image_end>
**Correct Option:** {correct_label}

**Your Task:**
Examine the final view. Confirm that your tracked features (shadows, edges, textures) have arrived at their expected positions after the cumulative rotation. Match this view to the correct option by identifying which option shares these exact feature positions. Select Option {correct_label}.

No bullet points. Write as a continuous paragraph.
"""


TASK3_SYSTEM_PROMPT_FEATURE = """You are reconstructing the chronological order of scrambled camera views around a static object. Your method is to track how 2-3 anchor features (edges, shadows, textures, background elements) transform along the orbital path, using their trajectories to identify when your view aligns with a candidate image.

**Rules:**
- The object is static; only the camera moves.
- You will see hints about view identity and targets. NEVER reveal this — write as natural discovery.
- Maintain an observational tone. Vary sentence openings.
"""

TASK3_STEP_PROMPT_FEATURE = _TASK3_INTERNAL_CONTEXT + """
**Your Task:**
Select 2-3 anchor features and describe their current positions. If the current view matches a candidate image, explain which feature alignments confirm the match. Then describe how these features must shift to reach the next perspective, and state the rotation.

**Constraints:** Do NOT mention "hints" or "provided data." No <think> tags. Output directly.
"""

TASK3_FINAL_PROMPT_FEATURE = """
**Context:**
- Trajectory complete.
- **Final View:** <image_start>[{final_img_abs_path}]<image_end>
- **Final View Identity:** {match_status_hint}
- **Correct Sequence:** {correct_sequence_str}
- **Correct Option:** {correct_label}

**Your Task:**
Confirm the final candidate match using your tracked features. Summarize the feature trajectory across the full orbit — how each anchor feature shifted from start to finish, and how this revealed the sequence of candidate images. State the sequence and select the correct option.

No bullet points. Continuous paragraph style.
"""


TASK4_SYSTEM_PROMPT_FEATURE = """You are tracking labeled keypoints on a static object as the camera orbits. Your method is feature-anchored: for each point, identify the local surface feature it sits on (a texture, edge, color boundary, or nearby marker) and track that feature's transformation across views.

**Rules:**
- The object is static; only the camera moves.
- Points are physically anchored to the surface — they move WITH their local features under perspective change.
- You will see labeled frames. Write as if you are deducing positions from feature analysis.
- Vary your sentence structure. Maintain a natural tone.
"""

TASK4_STEP_PROMPT_FEATURE = _TASK4_INTERNAL_CONTEXT + """
**Your Task:**
For each visible point, name the specific surface feature it's anchored to (e.g., "Point A sits at the junction of the dark ridge and the smooth white surface"). Then describe how the overall feature landscape must shift to reach the next perspective, and state the rotation.

**Constraints:** Do NOT mention "provided image." No <think> tags. Output directly.
"""

TASK4_FINAL_PROMPT_FEATURE = """
**Context:**
- **Final Tracked State:** <image_start>[{final_source_abs_path}]<image_end> (Points labeled A, B, C...).
- **Candidate Options:** <image_start>[{final_target_abs_path}]<image_end> (Points labeled 1, 2, 3...).
- **Correct Match:** Point {query_point_source_label} = Point {correct_target_label}
- **Correct Answer:** {correct_option}

**Your Task:**
For each lettered point, state its anchoring surface feature. Then examine the numbered points in the candidate image and find which sits on the same feature. Build the complete letter-to-number mapping, then answer the question.

No bullet points. Continuous paragraph style.
"""


# =============================================================================
#  Variant 3: "elimination" — 排除法思维
# =============================================================================

TASK1_SYSTEM_PROMPT_ELIMINATION = """You are reasoning about camera viewpoint changes around a static object using a process-of-elimination approach.

**Your Approach:**
- Instead of directly computing the answer, consider what CANNOT be true. Rule out impossible directions or angles based on visual evidence, then confirm the only remaining possibility.

**Rules:**
- The object is static; only the camera moves.
- Use environmental cues (shadows, reflections, floor) as evidence.
- You will see the true target view. NEVER reveal this — present your elimination as independent reasoning.
- Write naturally. Do not use bullet points or numbered lists in your output.
"""

TASK1_STEP_PROMPT_ELIMINATION = _TASK1_INTERNAL_CONTEXT + """
**Your Task:**
Consider the current view and the intended perspective. First, briefly rule out the wrong direction (e.g., "Rotating clockwise would move the shadow further left, which contradicts what I need — so that's ruled out"). Then confirm why the correct rotation is the only viable option, using at least one environmental cue. State the rotation.

**Constraints:** Do NOT mention "target view" or "provided image." No <think> tags. Output directly.
"""

TASK1_FINAL_PROMPT_ELIMINATION = """
**Context:**
Rotation complete.
**Final Image:** <image_start>[{final_img_abs_path}]<image_end>
**Correct Option:** {correct_label}

**Your Task:**
Examine the final view. Briefly eliminate the wrong options by noting mismatched features (e.g., "Option B shows the handle on the right, but my rotation should place it left — eliminated"). Confirm why Option {correct_label} is the only match.

No bullet points. Write as a continuous paragraph.
"""


TASK3_SYSTEM_PROMPT_ELIMINATION = """You are reconstructing the chronological order of scrambled camera views around a static object using elimination-based reasoning. At each step, consider which candidates could NOT match the current perspective, then confirm what does match.

**Rules:**
- The object is static; only the camera moves.
- Use environmental cues as evidence for elimination.
- You will see hints. NEVER reveal them — write as independent reasoning.
- No bullet points. Write naturally.
"""

TASK3_STEP_PROMPT_ELIMINATION = _TASK3_INTERNAL_CONTEXT + """
**Your Task:**
Assess the current view. If checking for a candidate match, briefly note why other candidates don't fit this angle (e.g., wrong shadow direction, wrong background position) before confirming the match. Then consider what the next perspective requires and state the rotation.

**Constraints:** Do NOT mention "hints" or "provided data." No <think> tags. Output directly.
"""

TASK3_FINAL_PROMPT_ELIMINATION = """
**Context:**
- Trajectory complete.
- **Final View:** <image_start>[{final_img_abs_path}]<image_end>
- **Final View Identity:** {match_status_hint}
- **Correct Sequence:** {correct_sequence_str}
- **Correct Option:** {correct_label}

**Your Task:**
Confirm the final match by eliminating other candidates. Summarize the elimination logic across the orbit — which candidates were ruled out at each stage — and state the resulting sequence. Select the correct option.

No bullet points. Continuous paragraph style.
"""


TASK4_SYSTEM_PROMPT_ELIMINATION = """You are tracking labeled keypoints on a static object as the camera orbits, using elimination to resolve ambiguities.

**Your Approach:**
- When point positions could be confused (e.g., two points near similar features), explicitly rule out the wrong identification before confirming the correct one.

**Rules:**
- The object is static; only the camera moves.
- Points are anchored to the surface.
- You will see labeled frames. Write as if reasoning through elimination.
- No bullet points. Write naturally.
"""

TASK4_STEP_PROMPT_ELIMINATION = _TASK4_INTERNAL_CONTEXT + """
**Your Task:**
Look at the current view. If any points could be confused with each other from this angle, explain why one identification is wrong before confirming the correct assignment. Then note the perspective shift needed and state the rotation.

**Constraints:** Do NOT mention "provided image." No <think> tags. Output directly.
"""

TASK4_FINAL_PROMPT_ELIMINATION = """
**Context:**
- **Final Tracked State:** <image_start>[{final_source_abs_path}]<image_end> (Points labeled A, B, C...).
- **Candidate Options:** <image_start>[{final_target_abs_path}]<image_end> (Points labeled 1, 2, 3...).
- **Correct Match:** Point {query_point_source_label} = Point {correct_target_label}
- **Correct Answer:** {correct_option}

**Your Task:**
Compare the two images. For the query point, eliminate numbered candidates that clearly don't match (wrong surface location, wrong relative position to neighbors). Confirm the correct match and answer the question.

No bullet points. Continuous paragraph style.
"""


# =============================================================================
#  Variant 4: "narrative" — 沉浸式叙述，第一人称体验
# =============================================================================

TASK1_SYSTEM_PROMPT_NARRATIVE = """You are mentally walking around an object, describing what you see as you go. Write in first person as a continuous inner monologue — as if narrating your thought process in real time.

**Rules:**
- The object is static; you are moving around it.
- Ground your observations in concrete visual details: what you see on the ground, in the background, on the object's surface.
- You will see the true target view. NEVER reveal this — narrate as if discovering each change naturally.
- Use varied, natural language. Never start consecutive steps the same way.
"""

TASK1_STEP_PROMPT_NARRATIVE = _TASK1_INTERNAL_CONTEXT + """
**Your Task:**
Continue your inner monologue. Describe what you currently see, what has changed since the last view, and what you expect to see as you continue moving. Weave in at least one ground-plane or background observation. End by deciding on the next movement.

**Constraints:** Do NOT mention "target view" or "provided image." No <think> tags. Output directly.
"""

TASK1_FINAL_PROMPT_NARRATIVE = """
**Context:**
Rotation complete.
**Final Image:** <image_start>[{final_img_abs_path}]<image_end>
**Correct Option:** {correct_label}

**Your Task:**
Wrap up your narration. Describe arriving at the final perspective — what the scene looks like now, how it feels to have completed the orbit. Then match this view to the correct option, explaining why it's the right one. Select Option {correct_label}.

No bullet points. First-person narrative style.
"""


TASK3_SYSTEM_PROMPT_NARRATIVE = """You are walking around a static object, piecing together the chronological order of scrambled photographs. Narrate your journey in first person — what you see, what you recognize, what clicks into place.

**Rules:**
- The object is static; you are moving around it.
- Ground your observations in visual details.
- You will see hints about matches. NEVER reveal them — narrate as real-time discovery.
- Use varied, natural language.
"""

TASK3_STEP_PROMPT_NARRATIVE = _TASK3_INTERNAL_CONTEXT + """
**Your Task:**
Continue your first-person narration. Describe the current scene. If it matches a candidate photo, describe the moment of recognition naturally (e.g., "Wait — this angle, with the shadow falling just so... this is exactly what Candidate Image 3 shows"). Then describe moving onward.

**Constraints:** Do NOT mention "hints" or "provided data." No <think> tags. Output directly.
"""

TASK3_FINAL_PROMPT_NARRATIVE = """
**Context:**
- Trajectory complete.
- **Final View:** <image_start>[{final_img_abs_path}]<image_end>
- **Final View Identity:** {match_status_hint}
- **Correct Sequence:** {correct_sequence_str}
- **Correct Option:** {correct_label}

**Your Task:**
Conclude your journey narration. Describe the final recognition, then recount the whole trip — "First I saw Image X, then as I moved further..." Build up to stating the full sequence and selecting the correct option.

No bullet points. First-person narrative style.
"""


TASK4_SYSTEM_PROMPT_NARRATIVE = """You are walking around an object, keeping your eye on specific labeled points as the perspective shifts. Narrate in first person — describe how each point moves in your visual field as you orbit.

**Rules:**
- The object is static; you are moving.
- Points are fixed on the surface — they shift in your view but stay on the same physical spot.
- You will see labeled frames. Narrate as if you're tracking points by eye.
- Use natural, varied language.
"""

TASK4_STEP_PROMPT_NARRATIVE = _TASK4_INTERNAL_CONTEXT + """
**Your Task:**
Continue narrating. Describe where each point appears from this angle — which ones are prominent, which are partially hidden. Note how the scene has shifted (shadows, background). Then describe deciding to move further and why.

**Constraints:** Do NOT mention "provided image." No <think> tags. Output directly.
"""

TASK4_FINAL_PROMPT_NARRATIVE = """
**Context:**
- **Final Tracked State:** <image_start>[{final_source_abs_path}]<image_end> (Points labeled A, B, C...).
- **Candidate Options:** <image_start>[{final_target_abs_path}]<image_end> (Points labeled 1, 2, 3...).
- **Correct Match:** Point {query_point_source_label} = Point {correct_target_label}
- **Correct Answer:** {correct_option}

**Your Task:**
You've arrived. Describe the final positions of each lettered point. Now look at the candidate image with numbered points — narrate the recognition process as you match letters to numbers. Answer the question.

No bullet points. First-person narrative style.
"""


# =============================================================================
#  Variant Registry: 每个 task 的所有 variant 及其参数配置
# =============================================================================

VARIANT_REGISTRY = {
    "camera_view_prediction": {
        "analytical": {
            "system": TASK1_SYSTEM_PROMPT,
            "step": TASK1_STEP_GENERATION_PROMPT,
            "final": TASK1_FINAL_VERIFICATION_PROMPT,
            "temperature": 0.7,
            "max_tokens": 512,
        },
        "concise": {
            "system": TASK1_SYSTEM_PROMPT_CONCISE,
            "step": TASK1_STEP_PROMPT_CONCISE,
            "final": TASK1_FINAL_PROMPT_CONCISE,
            "temperature": 0.7,
            "max_tokens": 256,
        },
        "feature_tracking": {
            "system": TASK1_SYSTEM_PROMPT_FEATURE,
            "step": TASK1_STEP_PROMPT_FEATURE,
            "final": TASK1_FINAL_PROMPT_FEATURE,
            "temperature": 0.7,
            "max_tokens": 384,
        },
        "elimination": {
            "system": TASK1_SYSTEM_PROMPT_ELIMINATION,
            "step": TASK1_STEP_PROMPT_ELIMINATION,
            "final": TASK1_FINAL_PROMPT_ELIMINATION,
            "temperature": 0.8,
            "max_tokens": 384,
        },
        "narrative": {
            "system": TASK1_SYSTEM_PROMPT_NARRATIVE,
            "step": TASK1_STEP_PROMPT_NARRATIVE,
            "final": TASK1_FINAL_PROMPT_NARRATIVE,
            "temperature": 0.9,
            "max_tokens": 384,
        },
    },
    "camera_view_ordering": {
        "analytical": {
            "system": TASK3_SYSTEM_PROMPT,
            "step": TASK3_STEP_GENERATION_PROMPT,
            "final": TASK3_FINAL_VERIFICATION_PROMPT,
            "temperature": 0.7,
            "max_tokens": 512,
        },
        "concise": {
            "system": TASK3_SYSTEM_PROMPT_CONCISE,
            "step": TASK3_STEP_PROMPT_CONCISE,
            "final": TASK3_FINAL_PROMPT_CONCISE,
            "temperature": 0.7,
            "max_tokens": 256,
        },
        "feature_tracking": {
            "system": TASK3_SYSTEM_PROMPT_FEATURE,
            "step": TASK3_STEP_PROMPT_FEATURE,
            "final": TASK3_FINAL_PROMPT_FEATURE,
            "temperature": 0.7,
            "max_tokens": 384,
        },
        "elimination": {
            "system": TASK3_SYSTEM_PROMPT_ELIMINATION,
            "step": TASK3_STEP_PROMPT_ELIMINATION,
            "final": TASK3_FINAL_PROMPT_ELIMINATION,
            "temperature": 0.8,
            "max_tokens": 384,
        },
        "narrative": {
            "system": TASK3_SYSTEM_PROMPT_NARRATIVE,
            "step": TASK3_STEP_PROMPT_NARRATIVE,
            "final": TASK3_FINAL_PROMPT_NARRATIVE,
            "temperature": 0.9,
            "max_tokens": 384,
        },
    },
    "keypoint_matching": {
        "analytical": {
            "system": TASK4_SYSTEM_PROMPT,
            "step": TASK4_STEP_GENERATION_PROMPT,
            "final": TASK4_FINAL_VERIFICATION_PROMPT,
            "temperature": 0.7,
            "max_tokens": 512,
        },
        "concise": {
            "system": TASK4_SYSTEM_PROMPT_CONCISE,
            "step": TASK4_STEP_PROMPT_CONCISE,
            "final": TASK4_FINAL_PROMPT_CONCISE,
            "temperature": 0.7,
            "max_tokens": 256,
        },
        "feature_tracking": {
            "system": TASK4_SYSTEM_PROMPT_FEATURE,
            "step": TASK4_STEP_PROMPT_FEATURE,
            "final": TASK4_FINAL_PROMPT_FEATURE,
            "temperature": 0.7,
            "max_tokens": 384,
        },
        "elimination": {
            "system": TASK4_SYSTEM_PROMPT_ELIMINATION,
            "step": TASK4_STEP_PROMPT_ELIMINATION,
            "final": TASK4_FINAL_PROMPT_ELIMINATION,
            "temperature": 0.8,
            "max_tokens": 384,
        },
        "narrative": {
            "system": TASK4_SYSTEM_PROMPT_NARRATIVE,
            "step": TASK4_STEP_PROMPT_NARRATIVE,
            "final": TASK4_FINAL_PROMPT_NARRATIVE,
            "temperature": 0.9,
            "max_tokens": 384,
        },
    },
}


def get_variant(task_type, variant_name=None):
    """
    获取指定 task 的 prompt variant 配置。

    Args:
        task_type: "camera_view_prediction" / "camera_view_ordering" / "keypoint_matching"
        variant_name: 指定 variant 名，None 则随机选择

    Returns:
        dict: {"system": ..., "step": ..., "final": ..., "temperature": ..., "max_tokens": ..., "variant_name": ...}
    """
    task_variants = VARIANT_REGISTRY.get(task_type, {})
    if not task_variants:
        raise ValueError(f"Unknown task type: {task_type}")

    if variant_name is None:
        variant_name = random.choice(list(task_variants.keys()))
    elif variant_name not in task_variants:
        raise ValueError(f"Unknown variant '{variant_name}' for task '{task_type}'. "
                         f"Available: {list(task_variants.keys())}")

    config = task_variants[variant_name].copy()
    config["variant_name"] = variant_name
    return config


def get_all_variant_names(task_type=None):
    """列出可用的 variant 名称"""
    if task_type:
        return list(VARIANT_REGISTRY.get(task_type, {}).keys())
    # 返回所有 task 的 variant（取交集）
    all_names = None
    for task_variants in VARIANT_REGISTRY.values():
        names = set(task_variants.keys())
        all_names = names if all_names is None else all_names & names
    return sorted(all_names) if all_names else []

"""
Question rewrite prompt 模板。

每个 task 有一套 rewrite prompt，用于指导 LLM 对 question 中的描述部分进行 paraphrase。
"""

# ============================================================
# 通用 rewrite 指令
# ============================================================
REWRITE_SYSTEM_PROMPT = "You are a helpful assistant that rewrites spatial reasoning questions. You preserve all semantic content while varying sentence structure, word choice, and phrasing."

REWRITE_USER_TEMPLATE = """Given a spatial reasoning question, rewrite ONLY the descriptive text to create a semantically equivalent but differently worded version.

Rules:
- Keep ALL [IMAGE] placeholders exactly as they are, in the same positions
- Keep the same core information: object type, rotation angle, rotation direction, and any other specific details
- Change the phrasing, sentence structure, and word choice
- Do NOT add or remove any information
- Do NOT include option labels (A/B/C/D) or image choices in your output
- Output ONLY the rewritten description text, nothing else

Original:
{description_text}

Rewritten:"""

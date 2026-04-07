"""
Question Rewriter: 核心 rewrite 逻辑。

负责：
1. 将 question 拆分为 description（需要 rewrite）和 options（原样保留）
2. 将 description 中的 <image_start>...<image_end> 临时替换为 [IMAGE] 占位符
3. 调用 LLM 进行 rewrite
4. 还原 image 占位符和 options
"""

import re
import logging
from typing import List, Dict, Tuple, Optional

from .prompts import REWRITE_SYSTEM_PROMPT, REWRITE_USER_TEMPLATE

logger = logging.getLogger(__name__)

# 匹配 image 占位符: <image_start>[xxx]<image_end>
IMAGE_TAG_PATTERN = re.compile(r'<image_start>\[.*?\]<image_end>')

# ============================================================
# Task1: Camera View Prediction
# ============================================================
# question 格式示例:
#   描述段落（含 1 个 image tag）
#   ...多段描述文字...
#
#   A. <image_start>[image_A]<image_end>
#   B. <image_start>[image_B]<image_end>
#   C. <image_start>[image_C]<image_end>
#   D. <image_start>[image_D]<image_end>

# ============================================================
# Task3: Camera View Ordering
# ============================================================
# question 格式示例:
#   描述段落（含 1 个 ref image tag）
#   ...
#   1. <image_start>[image_1]<image_end>
#   2. <image_start>[image_2]<image_end>
#   3. <image_start>[image_3]<image_end>
#   4. <image_start>[image_4]<image_end>
#   ...请求文字...
#   A. 2-1-4-3
#   B. ...
#   C. ...
#   D. ...

# ============================================================
# Task4: Keypoint Matching
# ============================================================
# question 格式示例:
#   描述段落（含 image_source tag）
#   ...
#   **Final view**: <image_start>[image_target]<image_end>
#
#   A. Point 3
#   B. Point 2
#   C. Point 4
#   D. Point 1


def _detect_task_type(question: str) -> str:
    """
    根据 question 文本特征自动检测 task 类型。

    返回: "task1", "task3", "task4"
    """
    if "chronological order" in question or "spatio-temporal sequence" in question or "correct sequence" in question:
        return "task3"
    if "same physical location" in question or "keypoint" in question.lower() or "Final view" in question:
        return "task4"
    # 默认 task1（camera view prediction）
    return "task1"


def _split_question_task1(question: str) -> Tuple[str, str]:
    """
    拆分 Task1 的 question 为 (description, options)。

    Options 部分以 "A. <image_start>" 开头的行为界。
    """
    # 找到选项开始位置: "A. <image_start>" 或 "\nA. <image_start>"
    match = re.search(r'\nA\.\s*<image_start>', question)
    if match:
        desc = question[:match.start()]
        opts = question[match.start():]
        return desc.strip(), opts

    # 备选: 直接找 "\nA. "
    match = re.search(r'\nA\.\s', question)
    if match:
        desc = question[:match.start()]
        opts = question[match.start():]
        return desc.strip(), opts

    logger.warning("Task1: Failed to split question into description and options.")
    return question, ""


def _split_question_task3(question: str) -> Tuple[str, str, str]:
    """
    拆分 Task3 的 question 为 (description_before_images, image_list + mid_text, options)。

    Task3 结构:
      [描述段1 - 含 ref image]
      [1. image_1 ... 4. image_4]
      [请求文字]
      [A. seq ... D. seq]

    我们把 numbered image list 看作不可改的结构部分。
    rewrite 对象: 描述段1 + 请求文字(image list后到选项前)

    返回: (desc_part1, numbered_images_block, mid_text_and_options)
    其中 desc_part1 是需要 rewrite 的第一段，
    numbered_images_block 是 "1. <image>...\n4. <image>..." 不可动，
    mid_text_and_options 包含请求文字 + ABCD 选项。

    实际处理: 把整段 description（去掉编号图片块和选项后的文本）拼起来做 rewrite。
    """
    # 找编号图片块开始位置: "1. <image_start>"
    img_list_match = re.search(r'\n1\.\s*<image_start>', question)
    # 找编号图片块结束位置: "4. <image_start>...<image_end>" 之后
    img_list_end_match = re.search(r'4\.\s*<image_start>\[.*?\]<image_end>', question)
    # 找选项开始位置
    opts_match = re.search(r'\nA\.\s', question)

    if img_list_match and img_list_end_match and opts_match:
        desc_before = question[:img_list_match.start()].strip()
        img_block = question[img_list_match.start():img_list_end_match.end()]
        text_between = question[img_list_end_match.end():opts_match.start()].strip()
        options = question[opts_match.start():]
        return desc_before, img_block, text_between, options

    logger.warning("Task3: Failed to split question structure. Falling back to simple split.")
    # Fallback: 简单拆分
    if opts_match:
        return question[:opts_match.start()].strip(), "", "", question[opts_match.start():]
    return question, "", "", ""


def _split_question_task4(question: str) -> Tuple[str, str]:
    """
    拆分 Task4 的 question 为 (description, options)。

    Options 以 "\nA. Point" 开头。
    """
    match = re.search(r'\nA\.\s*Point\s', question)
    if match:
        desc = question[:match.start()]
        opts = question[match.start():]
        return desc.strip(), opts

    # 备选
    match = re.search(r'\nA\.\s', question)
    if match:
        desc = question[:match.start()]
        opts = question[match.start():]
        return desc.strip(), opts

    logger.warning("Task4: Failed to split question into description and options.")
    return question, ""


def _replace_image_tags(text: str) -> Tuple[str, List[str]]:
    """
    将文本中的 <image_start>[xxx]<image_end> 替换为 [IMAGE]，
    返回替换后的文本和原始 tag 列表（按出现顺序）。
    """
    tags = IMAGE_TAG_PATTERN.findall(text)
    result = IMAGE_TAG_PATTERN.sub('[IMAGE]', text)
    return result, tags


def _restore_image_tags(text: str, tags: List[str]) -> str:
    """
    将 [IMAGE] 占位符按顺序还原为原始 image tag。
    如果 [IMAGE] 数量与 tags 不一致，记录警告并尽力还原。
    """
    result = text
    for tag in tags:
        result = result.replace('[IMAGE]', tag, 1)

    # 检查是否还有未还原的 [IMAGE]
    remaining = result.count('[IMAGE]')
    if remaining > 0:
        logger.warning(f"还有 {remaining} 个 [IMAGE] 未被还原（tags 不足）")

    return result


def parse_question(question: str) -> Dict:
    """
    解析 question，提取需要 rewrite 的文本部分。

    返回:
        {
            "task_type": str,
            "rewrite_text": str,          # 需要 rewrite 的纯文本（[IMAGE] 替代了 image tags）
            "image_tags": List[str],       # 被替换的 image tags
            "options": str,               # 原始选项部分
            "extra": dict,                # task3 特有的中间结构
        }
    """
    task_type = _detect_task_type(question)

    if task_type == "task1":
        desc, options = _split_question_task1(question)
        rewrite_text, image_tags = _replace_image_tags(desc)
        return {
            "task_type": task_type,
            "rewrite_text": rewrite_text,
            "image_tags": image_tags,
            "options": options,
            "extra": {},
        }

    elif task_type == "task3":
        result = _split_question_task3(question)
        desc_before, img_block, text_between, options = result

        # 将两段描述文字拼合为一段来 rewrite
        # 用特殊分隔符标记，方便后续拆回
        separator = "\n[NUMBERED_IMAGES_BLOCK]\n"
        combined_desc = desc_before + separator + text_between
        rewrite_text, image_tags = _replace_image_tags(combined_desc)

        return {
            "task_type": task_type,
            "rewrite_text": rewrite_text,
            "image_tags": image_tags,
            "options": options,
            "extra": {
                "img_block": img_block,
                "separator": separator,
            },
        }

    elif task_type == "task4":
        desc, options = _split_question_task4(question)
        rewrite_text, image_tags = _replace_image_tags(desc)
        return {
            "task_type": task_type,
            "rewrite_text": rewrite_text,
            "image_tags": image_tags,
            "options": options,
            "extra": {},
        }

    else:
        raise ValueError(f"Unknown task type: {task_type}")


def reassemble_question(parsed: Dict, rewritten_text: str) -> str:
    """
    将 LLM rewrite 后的文本与原始 options 重新组装为完整 question。

    参数:
        parsed: parse_question() 返回的结构
        rewritten_text: LLM rewrite 后的文本（含 [IMAGE] 占位符）
    """
    task_type = parsed["task_type"]
    image_tags = parsed["image_tags"]
    options = parsed["options"]

    # 还原 image tags
    restored_text = _restore_image_tags(rewritten_text, image_tags)

    if task_type == "task1":
        # 直接拼接: description + options
        return restored_text + options

    elif task_type == "task3":
        img_block = parsed["extra"]["img_block"]
        separator = parsed["extra"]["separator"]

        # 拆回两段
        if "[NUMBERED_IMAGES_BLOCK]" in restored_text:
            parts = restored_text.split("[NUMBERED_IMAGES_BLOCK]")
            desc_before = parts[0].strip()
            text_between = parts[1].strip() if len(parts) > 1 else ""
        else:
            # LLM 可能丢了分隔符，尝试保留原结构
            logger.warning("Task3: LLM lost the [NUMBERED_IMAGES_BLOCK] separator, using full text as desc_before")
            desc_before = restored_text.strip()
            text_between = ""

        # 重新组装
        result = desc_before + "\n" + img_block + "\n\n" + text_between + options
        return result

    elif task_type == "task4":
        return restored_text + options

    else:
        raise ValueError(f"Unknown task type: {task_type}")


def build_rewrite_messages(description_text: str) -> List[Dict[str, str]]:
    """
    构造发给 LLM 的 messages 列表（text-only，无图像）。
    """
    return [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": REWRITE_USER_TEMPLATE.format(description_text=description_text)},
    ]


def validate_rewrite(original_parsed: Dict, rewritten_text: str) -> Tuple[bool, str]:
    """
    验证 rewrite 结果的合法性。

    检查:
    1. [IMAGE] 占位符数量是否一致
    2. rewrite 后文本不为空
    3. rewrite 后文本与原始文本不完全相同

    返回: (is_valid, reason)
    """
    if not rewritten_text or not rewritten_text.strip():
        return False, "Rewritten text is empty"

    original_image_count = original_parsed["rewrite_text"].count("[IMAGE]")
    rewritten_image_count = rewritten_text.count("[IMAGE]")

    if original_image_count != rewritten_image_count:
        return False, (
            f"[IMAGE] count mismatch: original={original_image_count}, "
            f"rewritten={rewritten_image_count}"
        )

    # task3 需要检查 separator 是否保留
    if original_parsed["task_type"] == "task3":
        if "[NUMBERED_IMAGES_BLOCK]" in original_parsed["rewrite_text"]:
            if "[NUMBERED_IMAGES_BLOCK]" not in rewritten_text:
                return False, "Task3: [NUMBERED_IMAGES_BLOCK] separator was lost"

    if rewritten_text.strip() == original_parsed["rewrite_text"].strip():
        return False, "Rewritten text is identical to original"

    return True, "OK"

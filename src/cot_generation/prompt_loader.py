"""Prompt 加载器：从 Python 配置文件加载 prompt。

每个 prompt 文件需定义 PROMPTS dict，格式：
    PROMPTS = {
        "camera_view_prediction": {"system": ..., "step": ..., "final": ...},
        "camera_view_ordering":   {"system": ..., "step": ..., "final": ...},
        "keypoint_matching":      {"system": ..., "step": ..., "final": ...},
    }

支持两种调用方式：
    get_task_prompts("camera_view_prediction", "analytical")        # 简写名，查找 prompts/ 下的文件
    get_task_prompts("camera_view_prediction", "/abs/path/to.py")   # 绝对路径
"""

import importlib.util
import os

PROMPTS_DIR = os.path.join(os.path.dirname(__file__), 'prompts')

# 缓存已加载的 prompt 文件，避免重复 IO
_cache = {}


def load_prompts(filepath):
    """从 Python 文件加载 PROMPTS dict。

    Args:
        filepath: 绝对路径，或 prompts/ 下的简写名（如 "analytical"）

    Returns:
        dict: {task_type: {"system": ..., "step": ..., "final": ...}}
    """
    resolved = _resolve_path(filepath)

    if resolved in _cache:
        return _cache[resolved]

    spec = importlib.util.spec_from_file_location("_prompts", resolved)
    if spec is None:
        raise FileNotFoundError(f"Prompt file not found: {resolved}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    if not hasattr(mod, 'PROMPTS'):
        raise ValueError(f"{resolved} must define a PROMPTS dict")

    _cache[resolved] = mod.PROMPTS
    return mod.PROMPTS


def get_task_prompts(task_type, prompt_file):
    """加载指定 task 的 prompt 配置。

    Args:
        task_type: "camera_view_prediction" / "camera_view_ordering" / "keypoint_matching"
        prompt_file: prompt 文件路径或简写名

    Returns:
        dict: {"system": ..., "step": ..., "final": ..., "prompt_name": ...}
    """
    prompts = load_prompts(prompt_file)
    task_prompts = prompts.get(task_type)
    if not task_prompts:
        raise ValueError(f"Prompt file '{prompt_file}' missing task type: {task_type}")

    config = task_prompts.copy()
    config["prompt_name"] = os.path.splitext(os.path.basename(_resolve_path(prompt_file)))[0]
    return config


def list_builtin_prompts():
    """列出 prompts/ 目录下所有可用的 prompt 文件名。"""
    if not os.path.isdir(PROMPTS_DIR):
        return []
    return sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(PROMPTS_DIR)
        if f.endswith('.py') and f != '__init__.py'
    )


def _resolve_path(filepath):
    """将简写名解析为完整路径。"""
    if os.path.isabs(filepath) and os.path.exists(filepath):
        return filepath
    if os.path.exists(filepath):
        return os.path.abspath(filepath)
    # 尝试 prompts/ 目录下的简写
    candidate = os.path.join(PROMPTS_DIR, f"{filepath}.py")
    if os.path.exists(candidate):
        return candidate
    raise FileNotFoundError(
        f"Prompt file not found: '{filepath}'. "
        f"Available built-in prompts: {list_builtin_prompts()}"
    )

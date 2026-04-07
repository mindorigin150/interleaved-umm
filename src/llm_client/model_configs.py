"""
Model-specific generation parameter configurations.

This module provides centralized configuration for different LLM models,
allowing model-specific defaults for generation parameters like temperature,
top_p, top_k, etc.

Model matching is done by basename of the model path, so:
- '/path/to/Qwen3-VL-32B-Thinking' matches 'Qwen3-VL-32B-Thinking'
- '/different/server/Qwen3-VL-32B-Instruct/' matches 'Qwen3-VL-32B-Instruct'
"""

import os
from typing import Dict, Any


MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    # Qwen3-VL-32B-Thinking: Optimized for reasoning tasks
    "Qwen3-VL-32B-Thinking": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "max_tokens": 8192,
    },

    # Qwen3-VL-32B-Instruct: Optimized for instruction following
    "Qwen3-VL-32B-Instruct": {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "repetition_penalty": 1.0,
        "presence_penalty": 1.5,
        "frequency_penalty": 0.0,
        "max_tokens": 8192,
    },

    # Qwen3.5-27B: Thinking mode (default) - hybrid thinking/instruct model
    # Mode switching: pass enable_thinking=True/False to apply_chat_template
    "Qwen3.5-27B": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "repetition_penalty": 1.0,
        "presence_penalty": 1.5,
        "frequency_penalty": 0.0,
        "max_tokens": 32768,
    },
    "Gemma-4-31B-it": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "max_tokens": 8192,
    },
}


def get_model_config(model_path: str) -> Dict[str, Any]:
    """
    Get model-specific configuration by matching model name.

    Extracts the basename from the model path and looks it up in MODEL_CONFIGS.
    This allows the same model name to work across different server paths.

    Args:
        model_path: Full path to the model (e.g., '/path/to/Qwen3-VL-32B-Thinking')

    Returns:
        Dictionary of generation parameters for the model, or empty dict if not found.

    Examples:
        >>> get_model_config('/path/to/Qwen3-VL-32B-Thinking')
        {'temperature': 1.0, 'top_p': 0.95, ...}

        >>> get_model_config('/different/path/Qwen3-VL-32B-Instruct/')
        {'temperature': 0.7, 'top_p': 0.8, ...}

        >>> get_model_config('/path/to/unknown-model')
        {}
    """
    model_name = os.path.basename(model_path.rstrip('/'))
    return MODEL_CONFIGS.get(model_name, {})

import base64
import mimetypes
import os
import re
from PIL import Image

def encode_image_to_base64(image_path, read_fn=None):
    """读取图片并转换为 data:image/jpeg;base64,xxx 格式

    Args:
        image_path: 图片路径
        read_fn: 可选，callable(path) -> bytes。提供时用它读取，否则从文件系统读。
    """
    mime_type, _ = mimetypes.guess_type(image_path)
    if not mime_type:
        mime_type = "image/jpeg" # 默认 fallback

    if read_fn:
        raw_bytes = read_fn(image_path)
        if raw_bytes is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        encoded_string = base64.b64encode(raw_bytes).decode('utf-8')
    else:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        with open(image_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode('utf-8')

    return f"data:{mime_type};base64,{encoded_string}"

def parse_multimodal_text(text: str, read_fn=None) -> list:
    """
    【API 模式】解析文本，图片转 Base64。

    Args:
        text: 包含 <image_start>[path]<image_end> 标记的文本
        read_fn: 可选，callable(path) -> bytes。提供时用它读取图片字节。
    """
    pattern = r"<image_start>\[(.*?)\]<image_end>"
    content_list = []
    last_end = 0

    for match in re.finditer(pattern, text):
        start, end = match.span()
        image_path = match.group(1)

        if start > last_end:
            text_part = text[last_end:start]
            if text_part:
                content_list.append({"type": "text", "text": text_part})

        try:
            base64_url = encode_image_to_base64(image_path, read_fn=read_fn)
            content_list.append({
                "type": "image_url",
                "image_url": {"url": base64_url}
            })
        except Exception as e:
            print(f"Error encoding image {image_path}: {e}")
            content_list.append({"type": "text", "text": f"[Image Missing: {image_path}]"})

        last_end = end

    if last_end < len(text):
        content_list.append({"type": "text", "text": text[last_end:]})

    return content_list

def parse_multimodal_text_for_vllm(text: str, open_image_fn=None) -> list:
    """
    【本地 vLLM 模式】解析文本，图片直接加载为 PIL 对象。
    避免 Base64 编解码的开销。

    Args:
        text: 包含 <image_start>[path]<image_end> 标记的文本
        open_image_fn: 可选，callable(path) -> PIL.Image。提供时用它加载图片。
    """
    pattern = r"<image_start>\[(.*?)\]<image_end>"
    content_list = []
    last_end = 0

    for match in re.finditer(pattern, text):
        start, end = match.span()
        image_path = match.group(1)

        # 1. 文本部分
        if start > last_end:
            text_part = text[last_end:start]
            if text_part:
                content_list.append({"type": "text", "text": text_part})

        # 2. 图片部分 (直接加载 PIL)
        try:
            if open_image_fn:
                image = open_image_fn(image_path)
                if image is None:
                    print(f"Image not found: {image_path}")
                    content_list.append({"type": "text", "text": f"[Image Missing: {image_path}]"})
                else:
                    content_list.append({"type": "pil_image", "image": image})
            else:
                if os.path.exists(image_path):
                    image = Image.open(image_path).convert("RGB")
                    content_list.append({
                        "type": "pil_image",
                        "image": image
                    })
                else:
                    print(f"Image not found: {image_path}")
                    content_list.append({"type": "text", "text": f"[Image Missing: {image_path}]"})
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            content_list.append({"type": "text", "text": f"[Image Error]"})

        last_end = end

    if last_end < len(text):
        content_list.append({"type": "text", "text": text[last_end:]})

    return content_list

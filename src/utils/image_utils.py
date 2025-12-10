import base64
import mimetypes
import os
import re

def encode_image_to_base64(image_path):
    """读取图片并转换为 data:image/jpeg;base64,xxx 格式"""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
        
    mime_type, _ = mimetypes.guess_type(image_path)
    if not mime_type:
        mime_type = "image/jpeg" # 默认 fallback
        
    with open(image_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
        
    return f"data:{mime_type};base64,{encoded_string}"

def parse_multimodal_text(text: str) -> list:
    """
    解析包含 <image_start>[path]<image_end> 的文本，
    转换为 OpenAI API 需要的 content list 格式。
    """
    # 正则匹配 <image_start>[path]<image_end>
    # group(1) 将会是 path
    pattern = r"<image_start>\[(.*?)\]<image_end>"
    
    content_list = []
    last_end = 0
    
    for match in re.finditer(pattern, text):
        start, end = match.span()
        image_path = match.group(1)
        
        # 1. 添加图片前的文本
        if start > last_end:
            text_part = text[last_end:start]
            if text_part: # 过滤空字符串
                content_list.append({"type": "text", "text": text_part})
        
        # 2. 添加图片 (Base64)
        try:
            base64_url = encode_image_to_base64(image_path)
            content_list.append({
                "type": "image_url", 
                "image_url": {"url": base64_url}
            })
            # 调试打印，确保图片被处理了
            # print(f"Encoded image: {image_path}") 
        except Exception as e:
            print(f"Error encoding image {image_path}: {e}")
            # 如果图片读取失败，回退为文本，避免程序崩溃
            content_list.append({"type": "text", "text": f"[Image Missing: {image_path}]"})

        last_end = end
        
    # 3. 添加最后剩下的文本
    if last_end < len(text):
        content_list.append({"type": "text", "text": text[last_end:]})
        
    return content_list

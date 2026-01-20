import os
import sys
import math
from PIL import Image

def analyze_image(image_path):
    """分析单张图片并估算 Token 占用"""
    if not os.path.exists(image_path):
        print(f"❌ 错误: 找不到文件 {image_path}")
        return

    try:
        file_size_kb = os.path.getsize(image_path) / 1024
        with Image.open(image_path) as img:
            width, height = img.size
            img_format = img.format
            img_mode = img.mode

        # 估算 Token (以 Qwen2-VL / 常用多模态模型为例)
        # 逻辑：图片会被切成 28x28 的 patch
        tokens_estimate = math.ceil(width / 28) * math.ceil(height / 28)

        print(f"\n🔎 分析结果: {os.path.basename(image_path)}")
        print(f"  - 像素分辨率: {width} x {height}")
        print(f"  - 文件大小: {file_size_kb:.2f} KB")
        print(f"  - 格式: {img_format} ({img_mode})")
        print(f"  - 🚀 估算 VLM Tokens: ~{tokens_estimate}")
        
        if tokens_estimate > 2000:
            print(f"  ⚠️  警告: Token 数过高 ({tokens_estimate})！")
            print(f"      这会导致 vLLM 预处理极慢。建议 Resize 到 512x512 (约 330 tokens)。")
    except Exception as e:
        print(f"❌ 处理 {image_path} 时出错: {e}")

def main():
    # 如果运行脚本时没有传参数，默认检查当前目录
    target_path = sys.argv[1] if len(sys.argv) > 1 else "."

    if os.path.isfile(target_path):
        analyze_image(target_path)
    elif os.path.isdir(target_path):
        print(f"📂 正在扫描目录: {target_path}")
        for root, _, files in os.walk(target_path):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    analyze_image(os.path.join(root, file))
    else:
        print("❌ 错误: 输入的路径既不是文件也不是文件夹")

if __name__ == "__main__":
    main()

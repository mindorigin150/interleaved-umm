# scripts/run_llm_cot.py

import argparse
import json
import os
import sys
from dotenv import load_dotenv
from tqdm import tqdm

# 加载环境变量
load_dotenv()

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.llm_generation.api_client import AIAPIClient # 注意类名变化
from src.llm_generation.generator import CoTGenerator

def load_jsonl(path):
    data = []
    with open(path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data
def save_jsonl(data, path):
    with open(path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--image_root", type=str, required=True, help="Root directory for images (e.g., /path/to/project)")
    parser.add_argument("--model", type=str, default="gemini-3-flash-preview")
    # 允许命令行覆盖环境变量
    parser.add_argument("--api_key", type=str, default=os.getenv("API_KEY")) 
    parser.add_argument("--base_url", type=str, default=os.getenv("BASE_URL"))
    args = parser.parse_args()

    # 检查 URL 格式
    base_url = args.base_url
    if base_url and not base_url.endswith("/chat/completions"):
        # 简单的自动修正，假设是标准 OpenAI 格式
        if not base_url.endswith("/v1"):
             base_url = f"{base_url.rstrip('/')}/v1/chat/completions"
        else:
             base_url = f"{base_url.rstrip('/')}/chat/completions"
        print(f"⚠️ Auto-corrected BASE_URL to: {base_url}")

    # 2. 加载原始数据
    print(f"Loading oracle data from {args.input_file}...")
    oracle_data = load_jsonl(args.input_file)
    
    # 3. 【断点续传】检查已处理的结果
    processed_ids = set()
    if os.path.exists(args.output_file):
        print(f"Checking existing output file: {args.output_file}")
        existing_data = load_jsonl(args.output_file)
        for item in existing_data:
            # 只有当 reasoning 字段存在且非空时，才认为该条目已完成
            if item.get('reasoning') and item.get('reasoning').strip():
                # 使用 id 作为唯一标识，如果没有 id 则使用 question 内容
                uid = item.get('id') or item.get('question')
                processed_ids.add(uid)
    
    # 过滤掉已处理的条目
    to_process = [
        item for item in oracle_data 
        if (item.get('id') or item.get('question')) not in processed_ids
    ]
    
    # 初始化 Client
    client = AIAPIClient(
        api_key=args.api_key,
        base_url=base_url,
        api_type="openai"
    )
    
    # 初始化 Generator
    generator = CoTGenerator(
        client,
        image_root=args.image_root,
        model_name=args.model
    )

    # 5. 逐条处理并实时追加写入
    print("Starting CoT generation...")
    # 使用 'a' 模式（append），这样即使程序崩溃，之前写入的行也会保留
    with open(args.output_file, 'a', encoding='utf-8') as f:
        for item in tqdm(to_process, desc="Generating"):
            try:
                # 调用 generator 处理单条
                result = generator.process_single_entry(item)
                
                # 再次检查结果是否有效（防止 API 返回空结果）
                if result.get('reasoning'):
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
                    f.flush() # 强制刷新缓冲区，确保写入磁盘
                else:
                    print(f"\n⚠️ Warning: Empty reasoning for ID {item.get('id')}, skipping save.")
            except Exception as e:
                print(f"\n❌ Error processing ID {item.get('id')}: {e}")
                continue # 报错则跳过，继续下一条
    print(f"Done! Results saved to {args.output_file}")

if __name__ == "__main__":
    main()

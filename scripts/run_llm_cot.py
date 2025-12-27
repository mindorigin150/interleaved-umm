# scripts/run_llm_cot.py

import argparse
import json
import os
import sys
import asyncio
from dotenv import load_dotenv
from tqdm.asyncio import tqdm as asynctqdm
from tqdm import tqdm

load_dotenv()
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.llm_generation.api_client import AIAPIClient
from src.llm_generation.vllm_client import VLLMClient
from src.llm_generation.generator import CoTGenerator

def load_jsonl(path):
    data = []
    if not os.path.exists(path): return data
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip(): data.append(json.loads(line))
    return data

async def run_api_mode(generator, to_process, output_file, concurrency=20):
    """API 模式：使用 Semaphore 限制总任务数，防止内存溢出"""
    
    # 这里的 Semaphore 限制的是“同时处理的任务数”（包括图片加载和 API 请求）
    sem = asyncio.Semaphore(concurrency)

    async def task_wrapper(item, f, pbar):
        async with sem:  # 只有拿到令牌的任务才会开始加载图片和发起请求
            try:
                # 此时才会开始读取该 item 对应的图片
                result = await generator.process_single_entry(item)
                if result.get('Text Reasoning Trace'):
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
                    f.flush()
            except Exception as e:
                print(f"\n❌ Error processing {item.get('id')}: {e}")
            finally:
                pbar.update(1)

    print(f"🚀 API Mode: Processing {len(to_process)} entries with window size {concurrency}...")
    
    with open(output_file, 'a', encoding='utf-8') as f:
        with tqdm(total=len(to_process), desc="Generating (API)") as pbar:
            # 创建所有任务对象，但受 sem 限制，它们不会同时运行
            tasks = [task_wrapper(item, f, pbar) for item in to_process]
            await asyncio.gather(*tasks)
            
    await generator.client.close()


def run_vllm_mode(generator, to_process, output_file, batch_size):
    """vLLM 模式：利用 generator 内部的 Step-level 批处理"""
    print(f"🚀 vLLM Mode: Processing {len(to_process)} entries with batch_size={batch_size}...")
    # vLLM 的 process_batch 内部已经是优化过的同步批处理逻辑
    results = generator.process_batch(to_process, batch_size=batch_size)
    
    with open(output_file, 'a', encoding='utf-8') as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + '\n')
            f.flush()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--image_root", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["api", "vllm"], default="api")
    
    # API 参数
    parser.add_argument("--api_key", type=str, default=os.getenv("API_KEY"))
    parser.add_argument("--base_url", type=str, default=os.getenv("BASE_URL"))
    parser.add_argument("--concurrency", type=int, default=20)
    
    # vLLM 参数
    parser.add_argument("--tp_size", type=int, default=1)
    parser.add_argument("--gpu_mem", type=float, default=0.9)
    parser.add_argument("--batch_size", type=int, default=8)

    args = parser.parse_args()

    # 1. 加载与断点续传
    oracle_data = load_jsonl(args.input_file)
    processed_data = load_jsonl(args.output_file)
    processed_ids = {item.get('id') or item.get('question') for item in processed_data if item.get('Text Reasoning Trace')}
    to_process = [item for item in oracle_data if (item.get('id') or item.get('question')) not in processed_ids]

    if not to_process:
        print("✅ All entries already processed.")
        return

    # 2. 初始化 Client
    if args.mode == "api":
        # 修正 URL
        base_url = args.base_url
        if base_url and not base_url.endswith("/chat/completions"):
            base_url = f"{base_url.rstrip('/')}/v1/chat/completions" if "/v1" not in base_url else f"{base_url.rstrip('/')}/chat/completions"
        
        client = AIAPIClient(api_key=args.api_key, base_url=base_url, concurrency_limit=args.concurrency)
    else:
        client = VLLMClient(model_path=args.model, tensor_parallel_size=args.tp_size, gpu_memory_utilization=args.gpu_mem)

    # 3. 初始化 Generator
    generator = CoTGenerator(client, image_root=args.image_root, model_name=args.model)

    # 4. 执行
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    if args.mode == "api":
        asyncio.run(run_api_mode(generator, to_process, args.output_file))
    else:
        run_vllm_mode(generator, to_process, args.output_file, args.batch_size)

    print(f"🎉 Done! Results saved to {args.output_file}")

if __name__ == "__main__":
    main()

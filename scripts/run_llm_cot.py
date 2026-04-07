import argparse
import os
import sys
from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.utils.io_utils import load_jsonl, get_processed_ids
from src.cot_generation.runners.api_runner import run_api
from src.cot_generation.runners.vllm_runner import run_vllm

def main():
    parser = argparse.ArgumentParser(description="Run LLM CoT Generation")
    # I/O Args
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--image_root", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["api", "vllm"], default="api")

    # API Args
    parser.add_argument("--api_key", type=str, default=os.getenv("API_KEY"))
    parser.add_argument("--base_url", type=str, default=os.getenv("BASE_URL"))
    parser.add_argument("--concurrency", type=int, default=20)

    # vLLM Args
    parser.add_argument("--tp_size", type=int, default=1)
    parser.add_argument("--gpu_mem", type=float, default=0.9)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--dp_size", type=int, default=1, help="Data parallel worker count")

    # Prompt Config
    parser.add_argument("--prompt-file", type=str, default="analytical",
                        help="Prompt config file: absolute path or shorthand name "
                             "(e.g. 'analytical', 'concise', 'narrative')")

    # Generator Type Args
    parser.add_argument("--generator_type", type=str, default="interleaved",
                        choices=["interleaved", "text_only"],
                        help="Generator type: 'interleaved' for multi-turn text-image CoT, "
                             "'text_only' for single-turn pure text CoT with oracle info.")

    # Tar mode
    parser.add_argument("--tar_dir", type=str, default=None,
                        help="Directory containing per-category .tar files. "
                             "When provided, images are read from tars instead of filesystem.")

    args = parser.parse_args()

    # 构造 tar_reader 并挂在 args 上，供 runner 使用
    if args.tar_dir:
        from src.utils.co3d_tar_reader import CO3DTarReader
        args._tar_reader = CO3DTarReader.get_shared(args.tar_dir)
    else:
        args._tar_reader = None

    # 1. 准备数据 (通用逻辑)
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    oracle_data = load_jsonl(args.input_file)
    processed_ids = get_processed_ids(args.output_file)

    to_process = [
        item for item in oracle_data
        if (item.get('id') or item.get('question')) not in processed_ids
    ]

    # 调试用：限制数量 (可根据需要移除)
    # to_process = to_process[:10]

    if not to_process:
        print("✅ All entries already processed.")
        return

    # 2. 模式分发
    if args.mode == "api":
        run_api(args, to_process)
    else:
        run_vllm(args, to_process)

    print(f"🎉 Done! Results saved to {args.output_file}")

if __name__ == "__main__":
    main()

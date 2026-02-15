"""
Question Rewrite 入口脚本。

用法:
    # Dry run: 只测试 question 拆分和还原逻辑（不调 LLM）
    python scripts/run_question_rewrite.py \
        --input_dir data/questions/task1_metadata_4step_v5 \
        --output_dir /tmp/test_rewrite \
        --dry_run

    # vLLM 模式
    python scripts/run_question_rewrite.py \
        --input_dir data/questions/task1_metadata_4step_v5 \
        --output_dir data/questions/task1_metadata_4step_v5_rewrite \
        --mode vllm --model /path/to/qwen3-32b --batch_size 64 --tp_size 2

    # API 模式
    python scripts/run_question_rewrite.py \
        --input_dir data/questions/task1_metadata_4step_v5 \
        --output_dir data/questions/task1_metadata_4step_v5_rewrite \
        --mode api --model gpt-4o --concurrency 20
"""

import argparse
import asyncio
import glob
import json
import logging
import os
import sys
from tqdm import tqdm

from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.utils.io_utils import load_jsonl
from src.question_rewrite.rewriter import (
    parse_question,
    reassemble_question,
    build_rewrite_messages,
    validate_rewrite,
)

logger = logging.getLogger(__name__)


# ============================================================
# 文件扫描
# ============================================================
def scan_input_files(input_dir: str):
    """
    扫描 input_dir 下所有 {split}/{split}_*.jsonl 文件。

    返回: [(input_path, relative_path), ...]
    """
    files = []
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(input_dir, split)
        if not os.path.isdir(split_dir):
            continue
        pattern = os.path.join(split_dir, f"{split}_*.jsonl")
        for fpath in sorted(glob.glob(pattern)):
            rel_path = os.path.relpath(fpath, input_dir)
            files.append((fpath, rel_path))

    if not files:
        # 也支持不在 split 子目录下的 JSONL 文件
        for fpath in sorted(glob.glob(os.path.join(input_dir, "*.jsonl"))):
            rel_path = os.path.relpath(fpath, input_dir)
            files.append((fpath, rel_path))

    return files


# ============================================================
# Checkpoint recovery
# ============================================================
def get_processed_ids(output_path: str) -> set:
    """获取已处理的 ID 集合（用于断点续跑）。"""
    data = load_jsonl(output_path)
    return {item.get("id") for item in data if item.get("id")}


# ============================================================
# Dry Run
# ============================================================
def run_dry_run(input_files, output_dir):
    """
    Dry run: 不调 LLM，只测试 question 拆分和还原逻辑。
    将原始 question 拆分后直接用原始 rewrite_text 还原，验证无损性。
    """
    total = 0
    success = 0
    fail = 0

    for input_path, rel_path in input_files:
        data = load_jsonl(input_path)
        output_path = os.path.join(output_dir, rel_path)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        results = []
        for item in data:
            total += 1
            question = item.get("question", "")
            if not question:
                logger.warning(f"[{item.get('id', '?')}] Empty question, skipping.")
                results.append(item)
                fail += 1
                continue

            try:
                parsed = parse_question(question)
                # 用原始文本做还原，验证无损
                reconstructed = reassemble_question(parsed, parsed["rewrite_text"])

                # 比较原始和重组后的 question
                # 标准化空白以避免微小差异
                orig_normalized = " ".join(question.split())
                recon_normalized = " ".join(reconstructed.split())

                if orig_normalized == recon_normalized:
                    success += 1
                else:
                    fail += 1
                    logger.warning(
                        f"[{item.get('id', '?')}] Reconstruction mismatch!\n"
                        f"  task_type={parsed['task_type']}\n"
                        f"  ORIG: {question[:200]}...\n"
                        f"  RECON: {reconstructed[:200]}..."
                    )

                # Dry run 输出中保留原始 question 不变
                results.append(item)

            except Exception as e:
                fail += 1
                logger.error(f"[{item.get('id', '?')}] Parse error: {e}")
                results.append(item)

        # 写出
        with open(output_path, "w", encoding="utf-8") as f:
            for res in results:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")

    print(f"\n{'='*60}")
    print(f"Dry Run Results:")
    print(f"  Total: {total}")
    print(f"  Parse+Reconstruct OK: {success}")
    print(f"  Failures: {fail}")
    print(f"  Success Rate: {success/total*100:.1f}%" if total > 0 else "  No data")
    print(f"{'='*60}")


# ============================================================
# vLLM 模式
# ============================================================
def run_vllm(args, input_files):
    """vLLM 批量推理模式。"""
    from src.llm_client.vllm_client import VLLMClient

    print(f"🚀 初始化 vLLM 引擎: {args.model}")
    client = VLLMClient(
        model_path=args.model,
        tensor_parallel_size=args.tp_size,
        gpu_memory_utilization=args.gpu_mem,
    )

    for input_path, rel_path in input_files:
        output_path = os.path.join(args.output_dir, rel_path)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Checkpoint recovery
        processed_ids = get_processed_ids(output_path)

        data = load_jsonl(input_path)
        to_process = [item for item in data if item.get("id") not in processed_ids]

        if not to_process:
            print(f"✅ {rel_path}: All {len(data)} entries already processed.")
            continue

        print(f"📝 {rel_path}: {len(to_process)}/{len(data)} entries to process")

        # 解析所有 question
        parsed_items = []
        for item in to_process:
            question = item.get("question", "")
            if not question:
                parsed_items.append((item, None))
                continue
            try:
                parsed = parse_question(question)
                parsed_items.append((item, parsed))
            except Exception as e:
                logger.error(f"[{item.get('id', '?')}] Parse error: {e}")
                parsed_items.append((item, None))

        # 批量处理
        batch_size = args.batch_size
        with open(output_path, "a", encoding="utf-8") as f:
            for i in tqdm(range(0, len(parsed_items), batch_size), desc=f"Rewriting {rel_path}"):
                batch = parsed_items[i : i + batch_size]

                # 筛选有效的
                valid_indices = []
                batch_messages = []
                for j, (item, parsed) in enumerate(batch):
                    if parsed is not None:
                        valid_indices.append(j)
                        batch_messages.append(
                            build_rewrite_messages(parsed["rewrite_text"])
                        )

                # 调用 LLM
                if batch_messages:
                    results = client.generate_batch(
                        batch_messages,
                        verbose=False,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                    )
                else:
                    results = []

                # 组装结果
                result_idx = 0
                for j, (item, parsed) in enumerate(batch):
                    if parsed is None:
                        # 无法解析，保留原始
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                        continue

                    if j in valid_indices:
                        rewritten_text = results[result_idx].strip()
                        result_idx += 1

                        # 验证
                        is_valid, reason = validate_rewrite(parsed, rewritten_text)
                        if is_valid:
                            new_question = reassemble_question(parsed, rewritten_text)
                            item_copy = dict(item)
                            item_copy["question"] = new_question
                            item_copy["Question"] = new_question
                            item_copy["original_question"] = item["question"]
                            f.write(json.dumps(item_copy, ensure_ascii=False) + "\n")
                        else:
                            logger.warning(
                                f"[{item.get('id', '?')}] Rewrite validation failed: {reason}. "
                                f"Keeping original."
                            )
                            item_copy = dict(item)
                            item_copy["rewrite_failed_reason"] = reason
                            f.write(json.dumps(item_copy, ensure_ascii=False) + "\n")
                    else:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")

                f.flush()

        print(f"✅ {rel_path}: Done.")


# ============================================================
# API 模式
# ============================================================
async def _process_api_batch(client, model, parsed_items, output_path, concurrency, temperature, max_tokens):
    """API 异步并发处理。"""
    sem = asyncio.Semaphore(concurrency)

    async def rewrite_single(item, parsed, f, pbar):
        async with sem:
            try:
                messages = build_rewrite_messages(parsed["rewrite_text"])
                rewritten_text = await client.call_chat(
                    messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                rewritten_text = rewritten_text.strip()

                is_valid, reason = validate_rewrite(parsed, rewritten_text)
                if is_valid:
                    new_question = reassemble_question(parsed, rewritten_text)
                    item_copy = dict(item)
                    item_copy["question"] = new_question
                    item_copy["Question"] = new_question
                    item_copy["original_question"] = item["question"]
                    f.write(json.dumps(item_copy, ensure_ascii=False) + "\n")
                else:
                    logger.warning(
                        f"[{item.get('id', '?')}] Rewrite validation failed: {reason}. "
                        f"Keeping original."
                    )
                    item_copy = dict(item)
                    item_copy["rewrite_failed_reason"] = reason
                    f.write(json.dumps(item_copy, ensure_ascii=False) + "\n")
                f.flush()
            except Exception as e:
                logger.error(f"[{item.get('id', '?')}] API error: {e}")
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                f.flush()
            finally:
                pbar.update(1)

    # 分离有效/无效
    valid_tasks = []
    with open(output_path, "a", encoding="utf-8") as f:
        # 先写出无法解析的
        for item, parsed in parsed_items:
            if parsed is None:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            else:
                valid_tasks.append((item, parsed))

        if valid_tasks:
            with tqdm(total=len(valid_tasks), desc="Rewriting (API)") as pbar:
                tasks = [
                    rewrite_single(item, parsed, f, pbar)
                    for item, parsed in valid_tasks
                ]
                await asyncio.gather(*tasks)


def run_api(args, input_files):
    """API 异步模式。"""
    from src.llm_client.api_client import AIAPIClient

    base_url = args.base_url
    if base_url and not base_url.endswith("/chat/completions"):
        base_url = (
            f"{base_url.rstrip('/')}/v1/chat/completions"
            if "/v1" not in base_url
            else f"{base_url.rstrip('/')}/chat/completions"
        )

    client = AIAPIClient(
        api_key=args.api_key,
        base_url=base_url,
        concurrency_limit=args.concurrency,
    )

    try:
        for input_path, rel_path in input_files:
            output_path = os.path.join(args.output_dir, rel_path)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # Checkpoint recovery
            processed_ids = get_processed_ids(output_path)

            data = load_jsonl(input_path)
            to_process = [item for item in data if item.get("id") not in processed_ids]

            if not to_process:
                print(f"✅ {rel_path}: All {len(data)} entries already processed.")
                continue

            print(f"📝 {rel_path}: {len(to_process)}/{len(data)} entries to process")

            # 解析
            parsed_items = []
            for item in to_process:
                question = item.get("question", "")
                if not question:
                    parsed_items.append((item, None))
                    continue
                try:
                    parsed = parse_question(question)
                    parsed_items.append((item, parsed))
                except Exception as e:
                    logger.error(f"[{item.get('id', '?')}] Parse error: {e}")
                    parsed_items.append((item, None))

            asyncio.run(
                _process_api_batch(
                    client, args.model, parsed_items, output_path,
                    args.concurrency, args.temperature, args.max_tokens,
                )
            )
            print(f"✅ {rel_path}: Done.")
    finally:
        asyncio.run(client.close())


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Rewrite questions in metadata JSONL files using LLM paraphrase."
    )

    # I/O
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Input directory containing {split}/{split}_*.jsonl files")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for rewritten files")

    # Mode
    parser.add_argument("--mode", type=str, choices=["api", "vllm"], default="vllm",
                        help="Inference mode (default: vllm)")
    parser.add_argument("--model", type=str, default=None,
                        help="Model path (vLLM) or model name (API)")
    parser.add_argument("--dry_run", action="store_true",
                        help="Only test question parsing and reconstruction, no LLM calls")

    # vLLM Args
    parser.add_argument("--tp_size", type=int, default=1,
                        help="Tensor parallel size for vLLM")
    parser.add_argument("--gpu_mem", type=float, default=0.95,
                        help="GPU memory utilization for vLLM")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for vLLM inference")

    # API Args
    parser.add_argument("--api_key", type=str, default=os.getenv("API_KEY"),
                        help="API key (default: from env API_KEY)")
    parser.add_argument("--base_url", type=str, default=os.getenv("BASE_URL"),
                        help="API base URL (default: from env BASE_URL)")
    parser.add_argument("--concurrency", type=int, default=20,
                        help="API concurrency limit")

    # Generation params
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature")
    parser.add_argument("--max_tokens", type=int, default=1024,
                        help="Max tokens for LLM generation")

    args = parser.parse_args()

    # 验证参数
    if not args.dry_run and not args.model:
        parser.error("--model is required when not in dry_run mode")

    # 扫描输入文件
    input_files = scan_input_files(args.input_dir)
    if not input_files:
        print(f"❌ No JSONL files found in {args.input_dir}")
        return

    print(f"📂 Found {len(input_files)} JSONL files in {args.input_dir}")
    for _, rel_path in input_files:
        print(f"   - {rel_path}")

    os.makedirs(args.output_dir, exist_ok=True)

    # 分发
    if args.dry_run:
        print("\n🔍 Running in DRY RUN mode (no LLM calls)...\n")
        run_dry_run(input_files, args.output_dir)
    elif args.mode == "vllm":
        run_vllm(args, input_files)
    elif args.mode == "api":
        run_api(args, input_files)

    print(f"\n🎉 All done! Results saved to {args.output_dir}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    main()

import os
import json
from ray import worker
from tqdm import tqdm
from multiprocessing import get_context
from src.llm_client.vllm_client import VLLMClient
from src.cot_generation.interleaved_generator import CoTGenerator
from src.cot_generation.text_only_generator import TextOnlyCoTGenerator
from src.utils.io_utils import merge_shards


def create_generator(generator_type, client, image_root, model_name, prompt_file="analytical", tar_reader=None):
    """
    Factory function to create the appropriate generator.

    Args:
        generator_type: "interleaved" or "text_only"
        client: LLM client
        image_root: Image root directory
        model_name: Model name
        prompt_file: Prompt config file path or shorthand name
        tar_reader: Optional CO3DTarReader instance for tar-based image reading

    Returns:
        CoTGenerator or TextOnlyCoTGenerator
    """
    if generator_type == "text_only":
        return TextOnlyCoTGenerator(client, image_root, model_name, tar_reader=tar_reader)
    else:
        return CoTGenerator(client, image_root, model_name, prompt_file, tar_reader=tar_reader)

def _run_batch_generation(generator, entries, output_file, batch_size, verbose=False):
    """
    核心生成逻辑：批处理写入

    负责：
    1. 切分 batch
    2. 调用 generator
    3. 实时写入
    """
    total = len(entries)
    if verbose:
        print(f"[INFO] Processing {total} entries with batch size {batch_size}...", flush=True)

    # 使用 'a' 追加模式，如果需要覆盖需要手动清空文件
    with open(output_file, 'a', encoding='utf-8') as f:
        for i in tqdm(range(0, total, batch_size), desc='Batch Progress'):
            # 1. 切片
            batch_entries = entries[i : i + batch_size]
            # 2. 处理
            try:
                if verbose:
                    print(f"[DEBUG] Processing batch {i / 64}...", flush=True)
                batch_results = generator.process_batch(batch_entries, verbose)
            except Exception as e:
                print(f"[DEBUG] Error processing batch {i}: {e}", flush=True)

            # 3. 写入
            for res in batch_results:
                f.write(json.dumps(res, ensure_ascii=False) + '\n')
            # 4. 强制刷入磁盘
            f.flush()


def _worker_process(worker_id, entries, shard_path, args, cuda_visible_devices):
    """子进程入口"""
    if cuda_visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices

    client = VLLMClient(
        model_path=args.model,
        tensor_parallel_size=args.tp_size,
        gpu_memory_utilization=args.gpu_mem,
    )

    generator_type = getattr(args, 'generator_type', 'interleaved')
    # 多进程下需要重新创建 tar_reader（不能跨进程共享文件句柄）
    tar_dir = getattr(args, 'tar_dir', None)
    tar_reader = None
    if tar_dir:
        from src.utils.co3d_tar_reader import CO3DTarReader
        tar_reader = CO3DTarReader(tar_dir)
    generator = create_generator(
        generator_type=generator_type,
        client=client,
        image_root=args.image_root,
        model_name=args.model,
        prompt_file=getattr(args, 'prompt_file', 'analytical'),
        tar_reader=tar_reader,
    )

    os.makedirs(os.path.dirname(shard_path), exist_ok=True)
    _run_batch_generation(generator, entries, shard_path, args.batch_size, verbose=(worker_id == 0))

def run_vllm(args, to_process):
    """vLLM 模式入口：自动判断单进程还是多进程"""

    # 1. 单进程模式
    if args.dp_size <= 1:
        print(f"🚀 vLLM Single Process: {len(to_process)} entries")
        client = VLLMClient(args.model, args.tp_size, args.gpu_mem)

        generator_type = getattr(args, 'generator_type', 'interleaved')
        tar_reader = getattr(args, '_tar_reader', None)
        generator = create_generator(
            generator_type=generator_type,
            client=client,
            image_root=args.image_root,
            model_name=args.model,
            prompt_file=getattr(args, 'prompt_file', 'analytical'),
            tar_reader=tar_reader,
        )

        _run_batch_generation(generator, to_process, args.output_file, args.batch_size, verbose=True)
        return

    # 2. Data Parallel 模式
    shard_dir = args.output_file + ".shards"
    os.makedirs(shard_dir, exist_ok=True)

    # 分配数据
    dp_size = args.dp_size
    shards_entries = [[] for _ in range(dp_size)]
    for idx, entry in enumerate(to_process):
        shards_entries[idx % dp_size].append(entry)

    # 分配 GPU
    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    available_gpus = [g.strip() for g in cuda_env.split(",") if g.strip()] if cuda_env else [str(i) for i in range(dp_size * args.tp_size)]

    if len(available_gpus) < dp_size * args.tp_size:
        raise RuntimeError(f"Not enough GPUs. Need {dp_size * args.tp_size}, found {len(available_gpus)}")

    # 启动进程
    ctx = get_context("spawn")
    procs = []
    for i in range(dp_size):
        if not shards_entries[i]: continue

        gpu_group = ",".join(available_gpus[i * args.tp_size : (i + 1) * args.tp_size])
        shard_path = os.path.join(shard_dir, f"shard_{i}.jsonl")

        p = ctx.Process(
            target=_worker_process,
            args=(i, shards_entries[i], shard_path, args, gpu_group)
        )
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
        if p.exitcode != 0: raise RuntimeError(f"Worker {p.pid} failed.")

    # 合并结果
    merge_shards(args.output_file)

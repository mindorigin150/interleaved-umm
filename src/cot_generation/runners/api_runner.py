import asyncio
import json
from tqdm import tqdm
from src.llm_client.api_client import AIAPIClient
from src.cot_generation.interleaved_generator import CoTGenerator
from src.cot_generation.text_only_generator import TextOnlyCoTGenerator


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


async def _process_api_async(generator, to_process, output_file, concurrency):
    sem = asyncio.Semaphore(concurrency)

    async def task_wrapper(item, f, pbar):
        async with sem:
            try:
                result = await generator.process_single_entry(item)
                if result.get('Text Reasoning Trace'):
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
                    f.flush()
            except Exception as e:
                print(f"\n❌ Error processing {item.get('id')}: {e}")
            finally:
                pbar.update(1)

    print(f"🚀 API Mode: Processing {len(to_process)} entries...")
    with open(output_file, 'a', encoding='utf-8') as f:
        with tqdm(total=len(to_process), desc="Generating (API)") as pbar:
            tasks = [task_wrapper(item, f, pbar) for item in to_process]
            await asyncio.gather(*tasks)

def run_api(args, to_process):
    """API 模式入口"""
    # 处理 URL
    base_url = args.base_url
    if base_url and not base_url.endswith("/chat/completions"):
        base_url = f"{base_url.rstrip('/')}/v1/chat/completions" if "/v1" not in base_url else f"{base_url.rstrip('/')}/chat/completions"

    client = AIAPIClient(
        api_key=args.api_key,
        base_url=base_url,
        concurrency_limit=args.concurrency,
    )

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

    try:
        asyncio.run(_process_api_async(generator, to_process, args.output_file, args.concurrency))
    finally:
        asyncio.run(client.close())

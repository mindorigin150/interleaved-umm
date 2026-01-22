import json
import os
import glob


def load_jsonl(path):
    data = []
    if not os.path.exists(path): return data
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip(): data.append(json.loads(line))
    
    return data


def get_processed_ids(output_file):
    """获取已处理的 ID 集合（包含主文件和 shards）"""
    processed_data = load_jsonl(output_file)
    
    # 如果有分片文件，也一并读取
    shard_dir = output_file + ".shards"
    if os.path.exists(shard_dir):
        for sp in glob.glob(os.path.join(shard_dir, "shard_*.jsonl")):
            processed_data.extend(load_jsonl(sp))
            
    return {
        item.get('id') for item in processed_data if item.get('Text Reasoning Trace')
    }


def merge_shards(output_file):
    """合并分片文件到主文件"""
    shard_dir = output_file + ".shards"
    shard_paths = glob.glob(os.path.join(shard_dir, "shard_*.jsonl"))
    if not shard_paths:
        return
    print("🧵 Merging shard outputs into final file...")
    tmp_output = output_file + ".tmp"
    
    # 先写入原有的内容（如果需要保留）或者直接合并
    # 这里假设是追加模式，或者直接合并所有shard
    with open(tmp_output, "w", encoding="utf-8") as out_f:
        # 如果原文件存在，先读入（视需求而定，通常 Data Parallel 跑完是覆盖或追加）
        if os.path.exists(output_file):
             with open(output_file, "r", encoding="utf-8") as f:
                 out_f.write(f.read())
                 
        for sp in sorted(shard_paths):
            with open(sp, "r", encoding="utf-8") as in_f:
                out_f.write(in_f.read())
    
    os.replace(tmp_output, output_file)
    print(f"🎉 Merged results saved to {output_file}")
import json
import os
import glob
from tqdm import tqdm

def filter_jsonl_data():
    # --- 配置路径 ---
    log_file_path = "data/filter_log_seq_not_match_image/cleaning_result.jsonl"
    data_dir = "data/questions/task3_metadata_v3"
    
    # 1. 构建黑名单集合 {(category, sequence_name), ...}
    blacklist = set()
    if not os.path.exists(log_file_path):
        print(f"错误: 找不到日志文件 {log_file_path}")
        return

    print("正在读取过滤日志...")
    with open(log_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            # 如果 is_match 为 False，则加入黑名单
            if item.get("is_match") is False:
                blacklist.add((item["category"], item["sequence_name"]))
    
    print(f"黑名单加载完成，共计 {len(blacklist)} 条待删除序列。")

    # 2. 查找所有待处理的 jsonl 文件 (train, val, test 下的所有 jsonl)
    target_files = glob.glob(os.path.join(data_dir, "**/*.jsonl"), recursive=True)
    
    total_removed = 0
    
    # 3. 处理每一个数据文件
    for file_path in target_files:
        # 跳过日志文件本身，防止误删
        if "cleaning_result.jsonl" in file_path:
            continue
            
        filtered_data = []
        removed_count = 0
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                
                seq_id = data.get("sequence")
                
                # 从图片路径中提取 category
                # 路径示例: "data/raw_images_v3/toyplane/401_52145_102231/images/frame000102.jpg"
                # 我们取第 3 部分 (索引为 2)
                try:
                    first_image_path = list(data["images"].values())[0]
                    category = first_image_path.split('/')[2]
                except (KeyError, IndexError):
                    # 如果路径解析失败，尝试从 question 简单匹配（备选方案）
                    category = "unknown"
                
                # 检查是否在黑名单中
                if (category, seq_id) in blacklist:
                    removed_count += 1
                    total_removed += 1
                    continue
                else:
                    filtered_data.append(data)
        
        # 4. 如果有数据被删除，则重写文件
        if removed_count > 0:
            with open(file_path, 'w', encoding='utf-8') as f:
                for entry in filtered_data:
                    f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            print(f"文件 {file_path}: 删除了 {removed_count} 条数据")

    print(f"\n处理完成！")
    print(f"总计删除数据条数: {total_removed}")

if __name__ == "__main__":
    filter_jsonl_data()

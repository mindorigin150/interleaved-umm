#!/bin/bash

# 初始化
set -e

echo "任务开始运行"
eval "$(path_to_your_miniconda3/bin/conda) shell.bash hook"      # 激活 conda 环境
conda info --envs
conda activate your_conda_env
echo "conda环境已激活：$(which python)"

# 配置代理
export http_proxy=
export https_proxy=


# 脚本参数配置
MODEL=""        # path to your model
PROJECT_DIR=""  # path to your project root dir

cd $PROJECT_DIR

python scripts/run_llm_cot_vllm.py \
    --input_file "$PROJECT_DIR/data/test/task1_v2/train/example.jsonl" \
    --output_file "$PROJECT_DIR/data/test/task1_v2/train/example_qwen.jsonl" \
    --image_root "$PROJECT_DIR" \
    --model "$MODEL"
# Usage Guide

This document provides practical examples for running the dataset generation pipeline.

## Quick Start

### 1. Generate Task Metadata

Generate task metadata with oracle chains from CO3D dataset:

**Task 1 (Camera View Prediction):**
```bash
cd scripts/task_generation/task1
bash run_gen_task1_v3.sh
```

**Task 3 (Camera View Ordering):**
```bash
cd scripts/task_generation/task3
bash run_gen_task3_v3.sh
```

**Output:** JSONL files in `data/questions/task{N}_metadata_v3/`

### 2. Generate Chain-of-Thought Reasoning

The unified entry point `scripts/run_llm_cot.py` supports both API and vLLM modes.

**API Mode (OpenAI-compatible endpoints):**
```bash
python scripts/run_llm_cot.py \
    --input_file data/questions/task1_metadata_v3/train/train_1.jsonl \
    --output_file data/questions/task1_v3/train/train_1.jsonl \
    --image_root /run/determined/NAS1/public/lixinyuan/interleaved-umm \
    --model gpt-4o \
    --mode api \
    --concurrency 20
```

**vLLM Mode (Local inference):**
```bash
python scripts/run_llm_cot.py \
    --input_file data/questions/task1_metadata_v3/train/train_1.jsonl \
    --output_file data/questions/task1_v3/train/train_1.jsonl \
    --image_root /run/determined/NAS1/public/lixinyuan/interleaved-umm \
    --model /path/to/model \
    --mode vllm \
    --tp_size 2 \
    --gpu_mem 0.9 \
    --batch_size 8
```

**Output:** JSONL files with generated `reasoning` field containing `<think>` tags

### 3. Data Quality Verification

Verify data quality using cleaning pipeline:

```bash
python scripts/run_cleaning.py \
    --category apple \
    --root_path /path/to/co3d \
    --output_file data/cleaning/apple_quality.json \
    --model gpt-4o
```

### 4. Deploy to Cluster

Submit jobs to Determined AI cluster:

```bash
# From project root
det experiment create deploy/local/task1/config.yaml .
```

## Command Reference

### run_llm_cot.py

**Required Arguments:**
- `--input_file`: Path to metadata JSONL file
- `--output_file`: Path to save generated reasoning
- `--image_root`: Absolute path to project root (for resolving image paths)
- `--model`: Model name or path

**Mode Selection:**
- `--mode`: Choose between `api` or `vllm` (default: `api`)

**API Mode Options:**
- `--api_key`: API key (default: from `.env`)
- `--base_url`: API endpoint URL (default: from `.env`)
- `--concurrency`: Max concurrent requests (default: 20)

**vLLM Mode Options:**
- `--tp_size`: Tensor parallelism size (default: 1)
- `--gpu_mem`: GPU memory utilization 0-1 (default: 0.9)
- `--batch_size`: Batch size for step-level processing (default: 8)

**Features:**
- Automatic checkpoint recovery (skips already processed entries)
- Progress bar with completion tracking
- Incremental output writing (results saved as they complete)

### run_cleaning.py

**Required Arguments:**
- `--category`: CO3D category name (e.g., apple, car, chair)
- `--root_path`: Path to CO3D dataset root
- `--output_file`: Path to save quality report
- `--model`: Model name for verification

## Workflow Examples

### Complete Pipeline for Single Category

```bash
# 1. Generate Task 1 metadata
cd scripts/task_generation/task1
bash run_gen_task1_v3.sh

# 2. Generate CoT reasoning using API
cd ../../..
python scripts/run_llm_cot.py \
    --input_file data/questions/task1_metadata_v3/train/apple_train.jsonl \
    --output_file data/questions/task1_v3/train/apple_train.jsonl \
    --image_root $PWD \
    --model gpt-4o \
    --mode api

# 3. Verify quality
python scripts/run_cleaning.py \
    --category apple \
    --root_path /path/to/co3d \
    --output_file data/cleaning/apple_quality.json \
    --model gpt-4o
```

### Batch Processing with Cluster

For large-scale generation, use cluster deployment:

```bash
# 1. Update deploy/local/task1/config.yaml with your settings
# 2. Submit experiment
det experiment create deploy/local/task1/config.yaml .

# 3. Monitor progress
det experiment list
det experiment logs <experiment_id>
```

### Resuming Interrupted Generation

The script automatically resumes from checkpoint:

```bash
# If generation was interrupted, just re-run the same command
python scripts/run_llm_cot.py \
    --input_file data/questions/task1_metadata_v3/train/train_1.jsonl \
    --output_file data/questions/task1_v3/train/train_1.jsonl \
    --image_root $PWD \
    --model gpt-4o \
    --mode api

# It will skip entries that already have 'reasoning' field in output file
```

## Performance Tuning

### API Mode

**Concurrency:**
- Default: 20 concurrent requests
- Increase for faster API services: `--concurrency 50`
- Decrease if hitting rate limits: `--concurrency 10`

**Memory Management:**
- Semaphore prevents loading too many images simultaneously
- Each request loads images → sends API call → releases memory

### vLLM Mode

**Tensor Parallelism:**
- Single GPU: `--tp_size 1`
- 2 GPUs: `--tp_size 2`
- 4 GPUs: `--tp_size 4`

**Batch Size:**
- Smaller batches (4-8): Lower memory, more stable
- Larger batches (16-32): Higher throughput, requires more VRAM

**GPU Memory:**
- Conservative: `--gpu_mem 0.8`
- Aggressive: `--gpu_mem 0.95`

**Example for High-Memory GPU:**
```bash
python scripts/run_llm_cot.py \
    --mode vllm \
    --model /path/to/model \
    --tp_size 4 \
    --gpu_mem 0.95 \
    --batch_size 16 \
    --input_file data/questions/task1_metadata_v3/train/train_1.jsonl \
    --output_file data/questions/task1_v3/train/train_1.jsonl \
    --image_root $PWD
```

## Troubleshooting

### API Mode Issues

**Problem:** Rate limit errors
```bash
# Solution: Reduce concurrency
--concurrency 5
```

**Problem:** Timeout errors
```bash
# Solution: Already set to 900s timeout in api_client.py
# Check network connectivity and API service status
```

### vLLM Mode Issues

**Problem:** Out of memory (OOM)
```bash
# Solution 1: Reduce GPU memory utilization
--gpu_mem 0.7

# Solution 2: Reduce batch size
--batch_size 4

# Solution 3: Increase tensor parallelism
--tp_size 2
```

**Problem:** Model loading fails
```bash
# Solution: Ensure model path is correct and has proper permissions
ls -la /path/to/model
```

### General Issues

**Problem:** Images not found
```bash
# Solution: Verify image_root points to project root
--image_root /run/determined/NAS1/public/lixinyuan/interleaved-umm
```

**Problem:** Empty output
```bash
# Check input file format
head -1 data/questions/task1_metadata_v3/train/train_1.jsonl | jq .

# Verify required fields exist: id, question, chain, image_*
```

## Output Inspection

### Check Generated Reasoning

```bash
# View first entry with reasoning
head -1 data/questions/task1_v3/train/train_1.jsonl | jq .

# Expected fields:
# - id: unique identifier
# - question: original question text
# - reasoning: generated CoT with <think> tags
# - answer: correct answer option
```

### Count Completed Entries

```bash
# Count entries with reasoning
grep -c '"reasoning"' data/questions/task1_v3/train/train_1.jsonl

# Compare with total entries in input
wc -l data/questions/task1_metadata_v3/train/train_1.jsonl
```

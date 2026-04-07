# Configuration

This document describes environment variables, deployment configs, and other configuration settings.

## Environment Variables

Environment variables are stored in `.env` file at project root. **Never commit this file** as it contains sensitive API keys.

### Required Variables

**OpenAI-compatible API:**
```bash
BASE_URL=https://api.openai.com/v1/chat/completions
API_KEY=sk-your-api-key-here
```


### Creating .env File

```bash
# In project root
cat > .env << EOF
BASE_URL=https://api.openai.com/v1/chat/completions
API_KEY=your-api-key
EOF

# Ensure it's in .gitignore
echo ".env" >> .gitignore
```

### Using Environment Variables

The unified script `scripts/run_llm_cot.py` automatically loads `.env`:

```python
from dotenv import load_dotenv
load_dotenv()

# Access via os.getenv()
api_key = os.getenv("API_KEY")
base_url = os.getenv("BASE_URL")
```

You can override environment variables via command-line arguments:

```bash
python scripts/run_llm_cot.py \
    --api_key sk-custom-key \
    --base_url https://custom.api.com/v1/chat/completions \
    ...
```

## Deployment Configurations

Deployment configs are YAML files for Determined AI cluster experiments.

### Directory Structure

```
deploy/
├── local/
│   ├── task1/
│   │   └── config.yaml
│   ├── task3/
│   │   └── config.yaml
│   └── cleaning/
│       └── config.yaml
└── template/
    ├── task1/
    │   ├── run_api.sh
    │   └── run_vllm.sh
    └── task3/
        ├── run_api.sh
        └── run_vllm.sh
```

### Configuration File Format

**Example: `deploy/local/task1/config.yaml`**

```yaml
name: task1_cot_generation
description: Generate CoT reasoning for Task 1

# Resource allocation
resources:
  slots_per_trial: 4  # Number of GPUs
  resource_pool: compute-pool

# Entry point
entrypoint: bash deploy/template/task1/run_api.sh

# Bind mounts (for accessing NAS storage)
bind_mounts:
  - host_path: /run/determined/NAS1/public/lixinyuan/interleaved-umm
    container_path: /workspace
  - host_path: /run/determined/NAS1/public/co3d
    container_path: /data/co3d

# Environment variables
environment:
  environment_variables:
    - BASE_URL=${BASE_URL}
    - API_KEY=${API_KEY}
    - CUDA_VISIBLE_DEVICES=0,1,2,3

# Hyperparameters (accessible in entrypoint script)
hyperparameters:
  model: gpt-4o
  concurrency: 20
  batch_size: 8
```

### Key Configuration Fields

**Resources:**
- `slots_per_trial`: Number of GPUs per job
- `resource_pool`: Cluster resource pool name

**Entrypoint:**
- Points to shell script that executes the task
- Located in `deploy/template/`

**Bind Mounts:**
- Maps host directories to container paths
- Essential for accessing NAS storage and datasets
- Format: `host_path` → `container_path`

**Environment Variables:**
- Injected into container environment
- Can reference shell variables using `${VAR}`

**Hyperparameters:**
- Passed to entrypoint script
- Accessible via environment or command-line args

### Template Scripts

**API Mode Template: `deploy/template/task1/run_api.sh`**

```bash
#!/bin/bash

cd /workspace

python scripts/run_llm_cot.py \
    --input_file data/questions/task1_metadata_v3/train/train_1.jsonl \
    --output_file data/questions/task1_v3/train/train_1.jsonl \
    --image_root /workspace \
    --model ${MODEL:-gpt-4o} \
    --mode api \
    --concurrency ${CONCURRENCY:-20}
```

**vLLM Mode Template: `deploy/template/task1/run_vllm.sh`**

```bash
#!/bin/bash

cd /workspace

python scripts/run_llm_cot.py \
    --input_file data/questions/task1_metadata_v3/train/train_1.jsonl \
    --output_file data/questions/task1_v3/train/train_1.jsonl \
    --image_root /workspace \
    --model /path/to/model \
    --mode vllm \
    --tp_size ${TP_SIZE:-2} \
    --gpu_mem ${GPU_MEM:-0.9} \
    --batch_size ${BATCH_SIZE:-8}
```

### Submitting Jobs

```bash
# Submit experiment
det experiment create deploy/local/task1/config.yaml .

# List running experiments
det experiment list

# View logs
det experiment logs <experiment_id>

# Kill experiment
det experiment kill <experiment_id>
```

## Task Generation Configuration

Task generation scripts use command-line arguments and constants defined in Python files.

### Task 1 Configuration

**Script: `scripts/task_generation/task1/run_gen_task1_v3.sh`**

Key parameters passed to `gen_task1.py`:
- `--category`: CO3D category (e.g., apple, car)
- `--root_path`: CO3D dataset root
- `--output_dir`: Output directory for JSONL files
- `--min_angle`: Minimum rotation angle (default: 60°)
- `--max_angle`: Maximum rotation angle (default: 125°)
- `--min_interval`: Minimum separation between options (default: 25°)
- `--num_train`: Number of training samples
- `--num_val`: Number of validation samples

**Example:**
```bash
python src/task_generation/gen_task1.py \
    --category apple \
    --root_path /data/co3d \
    --output_dir data/questions/task1_metadata_v3 \
    --min_angle 60 \
    --max_angle 125 \
    --min_interval 25 \
    --num_train 1000 \
    --num_val 200
```

### Task 3 Configuration

**Script: `scripts/task_generation/task3/run_gen_task3_v3.sh`**

Key parameters passed to `gen_task3.py`:
- `--min_interval`: Minimum per-step rotation (default: 15°)
- `--max_interval`: Maximum per-step rotation (default: 40°)
- `--max_angle`: Total trajectory span (must be <180°)
- `--num_candidates`: Number of candidate images (fixed at 4)

## Image Path Configuration

### Relative Path Prefix

In task generation scripts, configure `image_prefix`:

```python
# gen_task1.py
image_prefix = "data/raw_images_v3/"

# Generated paths will be:
# data/raw_images_v3/apple/seq001/frame_001.jpg
```

### Absolute Path Resolution

In LLM generation, use `--image_root` to resolve absolute paths:

```bash
--image_root /run/determined/NAS1/public/lixinyuan/interleaved-umm

# Resolves to:
# /run/determined/NAS1/public/lixinyuan/interleaved-umm/data/raw_images_v3/apple/seq001/frame_001.jpg
```

## Model Configuration

### API Models

Supported models (OpenAI-compatible):
- `gpt-4o`
- `gpt-4-turbo`
- `gpt-4-vision-preview`
- Any custom model name supported by your API endpoint

### vLLM Models

Requires local model checkpoint:
- Qwen2-VL series
- InternVL series
- LLaVA series
- Any model supported by vLLM with vision capabilities

**Model Path Configuration:**
```bash
--model /run/determined/NAS1/models/Qwen2-VL-72B-Instruct
```

## Advanced Settings

### API Client Settings

**In `src/cot_generation/api_client.py`:**

```python
class AIAPIClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        api_type: str = "openai",
        concurrency_limit: int = 20  # Max concurrent requests
    ):
        self.semaphore = asyncio.Semaphore(concurrency_limit)
        self.client = httpx.AsyncClient(timeout=900)  # 15 min timeout
```

### vLLM Client Settings

**In `src/llm_client/vllm_client.py`:**

```python
class VLLMClient:
    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9
    ):
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
            max_model_len=65536,
            limit_mm_per_prompt={"image": 20}  # Max 20 images per prompt
        )
```

### Generator Settings

**In `src/cot_generation/interleaved_generator.py`:**

```python
# Temperature and max tokens
sampling_params = {
    "temperature": 0.7,
    "max_tokens": 65536
}
```

## Configuration Best Practices

1. **Environment Variables:**
   - Never commit `.env` to version control
   - Use different API keys for dev/prod
   - Document required variables in README

2. **Deployment Configs:**
   - Use template scripts for consistency
   - Keep sensitive data in environment variables
   - Version control deployment configs (without secrets)

3. **Resource Allocation:**
   - Match GPU count to tensor parallelism size
   - Leave memory headroom (use 0.8-0.9 GPU memory)
   - Monitor cluster resource usage

4. **Path Management:**
   - Use absolute paths in cluster jobs
   - Use relative paths in version-controlled configs
   - Resolve paths at runtime using `image_root`

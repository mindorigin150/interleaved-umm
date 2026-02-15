# CLAUDE.md

This file provides guidance to Claude Code when working with this repository.

## Project Overview

Spatial reasoning dataset generation for camera viewpoint prediction and ordering tasks using the CO3D dataset. Generates multimodal reasoning chains showing how camera views change as cameras orbit static objects.

## Tech Stack

- **Languages:** Python 3.8+
- **Core Libraries:** PyTorch3D (geometry), PIL/OpenCV (images), asyncio (concurrency)
- **LLM Clients:** OpenAI-compatible API (async), vLLM (batch inference)
- **Infrastructure:** Determined AI (cluster deployment)
- **Data Format:** JSONL with multimodal content

## Code Style

- Use relative imports within packages (`from .utils import ...`)
- Async functions for API calls, sync for vLLM batch processing
- Type hints encouraged but not required
- Docstrings for public APIs (Chinese or English)
- Keep functions focused and modular

## Directory Structure

```
src/
├── task_generation/          # Task generation (gen_task1-4.py, utils.py)
├── cot_generation/        # CoT generation (interleaved_generator.py, api_client.py, vllm_client.py)
└── utils/                 # Shared utilities (image_utils.py)

scripts/
├── task_generation/          # Generation scripts (task1/, task3/)
├── run_llm_cot.py         # Unified CoT entry point (API + vLLM)
├── run_cleaning.py        # Quality verification
└── filter/                # Data filtering tools

deploy/
├── local/                 # Cluster configs (task1/, task3/, cleaning/)
└── template/              # Run scripts (run_api.sh, run_vllm.sh)

docs/                      # Detailed documentation
data/                      # Generated datasets (not in repo)
debug/                     # Debug outputs (not in repo)
```

## Key Technical Concepts

**Geometry:**
- Camera poses: PyTorch3D convention `x_cam = x_world @ R + T`
- Ground plane: PCA-based automatic estimation (`get_sequence_geometry_pca()`)
- Rotation direction: Bird's-eye view (top-down perspective)

**Data Flow:**
```
CO3D → Task Generation (oracle chains) → LLM CoT Generation → Final JSONL
```

**Image Paths:**
- Generation: Relative paths with `image_prefix` (e.g., `data/raw_images_v3/`)
- LLM: Resolved via `--image_root` parameter to absolute paths
- Placeholder: `<image_start>[key]<image_end>` → parsed to API/vLLM format

## Common Commands

**Generate Task Metadata:**
```bash
cd scripts/task_generation/task1 && bash run_gen_task1_v3.sh
cd scripts/task_generation/task3 && bash run_gen_task3_v3.sh
```

**Generate CoT (Unified Script):**
```bash
# API mode
python scripts/run_llm_cot.py --mode api --model gpt-4o --concurrency 20 \
    --input_file [INPUT] --output_file [OUTPUT] --image_root [ROOT]

# vLLM mode
python scripts/run_llm_cot.py --mode vllm --model [MODEL_PATH] \
    --tp_size 2 --batch_size 8 --input_file [INPUT] --output_file [OUTPUT] --image_root [ROOT]
```

**Deploy to Cluster:**
```bash
det experiment create deploy/local/task1/config.yaml
```

## Important Files

- `src/task_generation/utils.py`: Core geometry utilities (PCA, angle calculations)
- `src/cot_generation/generator.py`: CoT orchestration with step-by-step generation
- `src/cot_generation/api_client.py`: Async API client with semaphore concurrency
- `scripts/run_llm_cot.py`: Unified entry point (replaces old `run_llm_cot_vllm.py`)


## Configuration

**Environment Variables** (`.env`, never commit):
- `BASE_URL`, `API_KEY`: OpenAI-compatible API

**Deployment:** YAML configs in `deploy/local/*/config.yaml`

## Tasks Overview

Four spatial reasoning tasks (see `docs/tasks.md` for details):
1. **Task 1:** Camera View Prediction (single rotation → select final view)
2. **Task 2:** Instruction Accumulation (multi-step rotations → select final view)
3. **Task 3:** View Ordering (reconstruct temporal order from scrambled views)
4. **Task 4:** Keypoint Matching (identify corresponding point across viewpoints)

## Documentation

Detailed documentation in `docs/`:
- **`docs/architecture.md`**: Pipeline, geometry, data structures, concurrency model
- **`docs/tasks.md`**: All task descriptions, parameters, examples
- **`docs/usage.md`**: Command reference, workflows, troubleshooting
- **`docs/configuration.md`**: Environment variables, deployment configs, settings

## Notes

- CO3D dataset must be mounted separately (NAS paths specific to cluster)
- Image data stored separately from annotations for storage optimization
- Cluster jobs use Determined AI experiment management
- Automatic checkpoint recovery: re-running scripts skips completed entries

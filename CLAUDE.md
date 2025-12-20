# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a spatial reasoning dataset generation project focused on camera viewpoint prediction and ordering tasks. The project uses the CO3D (Common Objects in 3D) dataset to generate multimodal reasoning chains showing how camera views change as a camera orbits around static objects.

## Core Architecture

### Three-Stage Pipeline

1. **Data Generation** (`src/action_state/`)
   - `gen_task1.py`: Camera View Prediction - Given an initial view and rotation parameters, predict what the object looks like from the new viewpoint
   - `gen_task3.py`: Camera View Ordering - Given a reference frame and scrambled candidate images, reconstruct the correct temporal order
   - `utils.py`: Shared geometry utilities including PCA-based ground plane estimation and camera pose calculations

2. **LLM Chain-of-Thought Generation** (`src/llm_generation/`)
   - `generator.py`: CoTGenerator class orchestrates multi-step reasoning generation
   - `prompts.py`: Task-specific system and step-generation prompts
   - `api_client.py`: OpenAI-compatible API client
   - `vllm_client.py`: vLLM inference client for local models
   - `cleaning_generator.py`: Data quality verification

3. **Deployment** (`deploy/local/`)
   - Configuration-driven execution on compute clusters
   - Supports distributed GPU jobs via Determined AI platform

### Key Geometric Concepts

- **Camera Poses**: Uses PyTorch3D conventions where `x_cam = x_world @ R + T`
- **Ground Plane Estimation**: PCA-based fitting of camera trajectory to automatically determine scene orientation
- **Relative Angles**: Computed via azimuthal projection onto the estimated ground plane
- **Rotation Direction**: "clockwise" and "anticlockwise" defined from bird's-eye view (top-down perspective)

### Data Flow

```
CO3D Raw Data → Frame Annotation Parsing → Geometric Filtering →
Task Generation (with Oracle Chain) → LLM CoT Generation →
Final Dataset (JSONL with <think> tags)
```

## Common Commands

### Generate Task Metadata

Task 1 (Camera View Prediction):
```bash
cd scripts/action_state/task1
bash run_gen_task1_v3.sh
```

Task 3 (Camera View Ordering):
```bash
cd scripts/action_state/task3
bash run_gen_task3_v3.sh
```

### Generate Chain-of-Thought Reasoning

Using OpenAI-compatible API:
```bash
python scripts/run_llm_cot.py \
    --input_file data/questions/task1_metadata_v3/train/train_1.jsonl \
    --output_file data/questions/task1_v3/train/train_1.jsonl \
    --image_root /run/determined/NAS1/public/lixinyuan/interleaved-umm \
    --model gpt-4o
```

Using local vLLM server:
```bash
python scripts/run_llm_cot_vllm.py \
    --input_file [INPUT_FILE] \
    --output_file [OUTPUT_FILE] \
    --image_root [PROJECT_ROOT] \
    --model [MODEL_PATH] \
    --tp_size 2 \
    --gpu_memory_utilization 0.9
```

### Data Quality Verification

```bash
python scripts/run_cleaning.py \
    --category [CATEGORY_NAME] \
    --root_path [CO3D_ROOT] \
    --output_file [OUTPUT_JSON] \
    --model [MODEL_NAME]
```

### Deploy to Cluster

```bash
# From project root
det experiment create deploy/local/task1/config.yaml .
```

## Configuration

- **Environment Variables**: Stored in `.env` (contains API keys - never commit)
  - `BASE_URL`: OpenAI-compatible API endpoint
  - `API_KEY`: API authentication key
  - `QWEN_API_KEY`, `QWEN_BASE_URL`: Qwen API credentials

- **Deployment Configs**: `deploy/local/*/config.yaml`
  - Specifies resource pools, GPU allocation, and container mounts
  - `entrypoint` points to corresponding `run.sh` script

## Important Implementation Details

### Image Path Handling

The codebase uses a two-stage path reference system:
1. **Generation Stage**: Stores relative paths with a configurable `image_prefix` (e.g., `data/raw_images_v3/`)
2. **LLM Stage**: Resolves to absolute paths by joining with `image_root` parameter

When processing images, the pattern `<image_start>[image_key]<image_end>` is used as a placeholder that gets replaced with actual image content by:
- `parse_multimodal_text()` for API clients (converts to OpenAI format)
- `parse_multimodal_text_for_vllm()` for vLLM (converts to vLLM format)

### Oracle Chain Structure

Task generation creates an "oracle chain" containing:
- `chain`: List of reasoning steps with ground-truth intermediate images
- `step_index`: Position in the chain
- `action`: Rotation parameters (degrees, direction, cumulative angle)
- `result_image_key`: Reference to the intermediate view
- `is_key_frame` (Task 3 only): Whether this view matches a candidate image

The LLM generator uses this oracle to produce coherent reasoning that appears to "derive" each step naturally.

### Geometry Calibration

- V1/V2: Used fixed CO3D ground normal from GitHub Issue #64: `(-0.0396, -0.8306, -0.5554)`
- V3 (current): PCA-based automatic ground plane estimation via `get_sequence_geometry_pca()`
  - More robust to category-specific variations
  - Eliminates manual calibration

### Task-Specific Constraints

**Task 1 (Camera View Prediction)**:
- `min_angle`, `max_angle`: Valid range for total rotation (e.g., 60-125°)
- `min_interval`: Minimum angular separation between any two options (typically 25°)
- CoT feasibility check: Rejects samples where intermediate steps lack nearby frames

**Task 3 (Camera View Ordering)**:
- `min_interval`, `max_interval`: Per-step rotation range (e.g., 15-40°)
- `max_angle`: Total trajectory span (<180°)
- Always 4 candidate images forming a monotonic angular sequence

## Directory Structure

- `src/action_state/`: Task generation logic
- `src/llm_generation/`: CoT generation and API clients
- `src/utils/`: Image processing utilities
- `scripts/`: Runnable scripts for generation and analysis
- `scripts/filter/`: Data filtering and quality control
- `deploy/`: Cluster deployment configurations
- `data/`: Generated datasets (not in repo)
- `debug/`: Debugging outputs and visualizations (not in repo)
- `configs/`: Legacy configuration files

## Notes

- This project uses the CO3D dataset which must be mounted separately
- The codebase assumes access to specific NAS paths (e.g., `/run/determined/NAS1/`)
- Cluster jobs use Determined AI's experiment management system
- Image data is stored separately from annotations to optimize storage

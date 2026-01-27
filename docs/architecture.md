# Architecture

This document describes the core architecture and technical concepts of the spatial reasoning dataset generation pipeline.

## Pipeline Overview

The system consists of three main stages:

```
CO3D Raw Data → Frame Annotation Parsing → Geometric Filtering →
Task Generation (with Oracle Chain) → LLM CoT Generation →
Final Dataset (JSONL with <think> tags)
```

### Stage 1: Data Generation (`src/task_generation/`)

Generates task metadata with oracle reasoning chains from CO3D dataset.

**Key Components:**
- `gen_task1.py`: Camera View Prediction task generator
- `gen_task2.py`: Camera Instruction Accumulation task generator
- `gen_task3.py`: Camera View Ordering task generator
- `gen_task4.py`: Cross-viewpoint Keypoint Matching task generator
- `utils.py`: Shared geometry utilities (PCA-based ground plane estimation, camera pose calculations)

**Output:** JSONL files with task metadata and oracle chains

### Stage 2: LLM Chain-of-Thought Generation (`src/cot_generation/`)

Converts oracle chains into natural language reasoning with multimodal content.

**Key Components:**
- `generator.py`: `CoTGenerator` class orchestrates multi-step reasoning generation
- `prompts.py`: Task-specific system and step-generation prompts
- `api_client.py`: Async OpenAI-compatible API client (supports genuine concurrency)
- `vllm_client.py`: vLLM inference client for local models with batch processing
- `cleaning_generator.py`: Data quality verification

**Output:** JSONL files with generated `<think>` reasoning chains

### Stage 3: Deployment (`deploy/`)

Configuration-driven execution on compute clusters using Determined AI platform.

**Configurations:**
- `deploy/local/task1/`: Task 1 deployment configs
- `deploy/local/task3/`: Task 3 deployment configs
- `deploy/local/cleaning/`: Data cleaning deployment configs
- `deploy/template/`: Template scripts for API and vLLM modes

## Geometric Concepts

### Camera Poses

Uses PyTorch3D conventions where:
```
x_cam = x_world @ R + T
```
- `R`: 3x3 rotation matrix
- `T`: 3D translation vector

### Ground Plane Estimation

**Version Evolution:**
- **V1/V2**: Fixed CO3D ground normal from GitHub Issue #64: `(-0.0396, -0.8306, -0.5554)`
- **V3 (Current)**: PCA-based automatic estimation via `get_sequence_geometry_pca()`
  - Fits principal components to camera trajectory
  - More robust to category-specific variations
  - Eliminates manual calibration

**Implementation:** See `src/task_generation/utils.py:get_sequence_geometry_pca()`

### Relative Angles

Computed via azimuthal projection onto the estimated ground plane:

1. Project camera positions onto ground plane
2. Compute angle from sequence center to each camera position
3. Calculate relative rotation between camera pairs

**Rotation Direction:** Defined from bird's-eye view (top-down perspective):
- "clockwise": Camera moves clockwise when viewed from above
- "anticlockwise": Camera moves counter-clockwise when viewed from above

## Data Structures

### Oracle Chain Structure

Task generation creates an "oracle chain" containing ground-truth reasoning steps:

```json
{
  "chain": [
    {
      "step_index": 0,
      "action": {
        "degrees": 30,
        "direction": "clockwise",
        "cumulative_angle": 30
      },
      "result_image_key": "frame_123.jpg",
      "is_key_frame": true  // Task 3 only
    }
  ]
}
```

The LLM generator uses this oracle to produce coherent reasoning that appears to "derive" each step naturally.

### Image Path Handling

Two-stage path reference system:

1. **Generation Stage**: Stores relative paths with configurable `image_prefix`
   - Example: `data/raw_images_v3/apple/seq001/frame_001.jpg`

2. **LLM Stage**: Resolves to absolute paths by joining with `image_root` parameter
   - Example: `/run/determined/NAS1/public/lixinyuan/interleaved-umm/data/raw_images_v3/...`

**Multimodal Placeholders:**
- Pattern: `<image_start>[image_key]<image_end>`
- Parsed by `parse_multimodal_text()` for API clients (converts to OpenAI format)
- Parsed by `parse_multimodal_text_for_vllm()` for vLLM (converts to vLLM format with PIL images)

## Unified Entry Point

As of commit `69d8349`, the codebase uses a unified entry script:

**`scripts/run_llm_cot.py`**: Supports both API and vLLM modes
- `--mode api`: Uses async `AIAPIClient` with semaphore-based concurrency control
- `--mode vllm`: Uses `VLLMClient` with step-level batch processing
- Automatic checkpoint recovery (skips already processed entries)

**Removed:** `scripts/run_llm_cot_vllm.py` (functionality merged into unified script)

## Concurrency Model

### API Mode
- Uses `asyncio.Semaphore` to limit concurrent requests (default: 20)
- Prevents memory overflow from loading too many images simultaneously
- Each task acquires semaphore → loads images → sends API request → releases semaphore

### vLLM Mode
- Step-level batching: Groups steps from multiple entries into batches
- More efficient GPU utilization
- Synchronous execution (vLLM handles internal parallelism)

## Directory Structure

```
src/
├── task_generation/          # Task generation logic
│   ├── gen_task1.py       # Camera view prediction
│   ├── gen_task2.py       # Instruction accumulation
│   ├── gen_task3.py       # View ordering
│   ├── gen_task4.py       # Keypoint matching
│   └── utils.py           # Geometry utilities
├── llm_client/            # LLM client
│   ├── api_client.py      # Async API client
│   └── vllm_client.py     # vLLM batch client
├── cot_generation/        # CoT generation
│   ├── generator.py       # Main orchestrator
│   ├── prompts.py         # Task-specific prompts
│   ├── api_client.py      # Async API client
│   ├── vllm_client.py     # vLLM batch client
│   └── cleaning_generator.py
└── utils/
    └── image_utils.py     # Image processing

scripts/
├── task_generation/          # Task generation scripts
│   ├── task1/
│   └── task3/
├── run_llm_cot.py         # Unified CoT generation entry
├── run_cleaning.py        # Data quality verification
└── filter/                # Data filtering utilities

deploy/
├── local/                 # Cluster deployment configs
│   ├── task1/
│   ├── task3/
│   └── cleaning/
└── template/              # Template run scripts

data/                      # Generated datasets (not in repo)
debug/                     # Debugging outputs (not in repo)
configs/                   # Legacy configuration files
```

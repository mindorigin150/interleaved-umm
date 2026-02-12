#!/bin/bash

# locate directory of script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# infer script path and other paths
PROJECT_ROOT="$SCRIPT_DIR/../../.."
SRC_DIR="$PROJECT_ROOT/src"

export PYTHONPATH="$SRC_DIR:$PYTHONPATH"

ROOT_PATH="/run/determined/NAS1/public/lixinyuan/interleaved-co3d"
OUTPUT_DIR="$PROJECT_ROOT/data/questions/task3_metadata_9step_v5"
# OUTPUT_DIR="$PROJECT_ROOT/test_data"

FILTER_PATH="$PROJECT_ROOT/data/filter_log_v4_pca"

mkdir -p "$OUTPUT_DIR"



# running configs
IMAGE_PREFIX="data/raw_images_v5"
# empty string represents all categories
CATEGORY=""
NUM_SAMPLES=1

MIN_INTERVAL=14.0
MAX_INTERVAL=20.0
NUM_FRAMES=9

TRAIN_RATIO=0.9
VAL_RATIO=0.05
TEST_RATIO=0.05
MAX_ITEMS=50000

SEED=42


python -m task_generation.gen_task3 \
    --root_path "$ROOT_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --image_prefix "$IMAGE_PREFIX" \
    --filter_path "$FILTER_PATH" \
    --category "$CATEGORY" \
    --num_samples "$NUM_SAMPLES" \
    --min_interval "$MIN_INTERVAL" \
    --max_interval "$MAX_INTERVAL" \
    --train_ratio "$TRAIN_RATIO" \
    --val_ratio "$VAL_RATIO" \
    --test_ratio "$TEST_RATIO" \
    --max_items "$MAX_ITEMS" \
    --seed "$SEED" \
    --num_frames "$NUM_FRAMES"
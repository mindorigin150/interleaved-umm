#!/bin/bash
# v3 使用 pca 而非固定法向量

# locate directory of script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# infer script path and other paths
PROJECT_ROOT="$SCRIPT_DIR/../../.."
SRC_DIR="$PROJECT_ROOT/src"

export PYTHONPATH="$SRC_DIR:$PYTHONPATH"

ROOT_PATH="/run/determined/NAS1/public/lixinyuan/interleaved-co3d"
OUTPUT_DIR="$PROJECT_ROOT/data/questions/task1_metadata_2step_v5"
# OUTPUT_DIR="$PROJECT_ROOT/test_data"

FILTER_PATH="$PROJECT_ROOT/data/filter_log_v4_pca"

mkdir -p "$OUTPUT_DIR"


# running configs
IMAGE_PREFIX="data/raw_images_v5"
# empty string represents all categories
CATEGORY=""
NUM_SAMPLES=2

MIN_INTERVAL_FOR_REASONING=30.0
MAX_INTERVAL_FOR_REASONING=100.0
MIN_INTERVAL_FOR_OPTIONS=45.0
NUM_FRAMES=2

TRAIN_RATIO=0.9
VAL_RATIO=0.05
TEST_RATIO=0.05
MAX_ITEMS=50000

SEED=42


PATH_ARGS=(
    --root_path "$ROOT_PATH"
    --output_dir "$OUTPUT_DIR"
    --image_prefix "$IMAGE_PREFIX"
    --filter_path "$FILTER_PATH"
)

SAMPLING_ARGS=(
    --category "$CATEGORY"
    --num_samples "$NUM_SAMPLES"
    --seed "$SEED"
)

GEOMETRY_ARGS=(
    --min_interval_for_reasoning "$MIN_INTERVAL_FOR_REASONING"
    --max_interval_for_reasoning "$MAX_INTERVAL_FOR_REASONING"
    --min_interval_for_options "$MIN_INTERVAL_FOR_OPTIONS"
    --num_frames "$NUM_FRAMES"
)

SPLIT_ARGS=(
    --train_ratio "$TRAIN_RATIO"
    --val_ratio "$VAL_RATIO"
    --test_ratio "$TEST_RATIO"
    --max_items "$MAX_ITEMS"
)




python -m task_generation.gen_task1 \
    "${PATH_ARGS[@]}" \
    "${SAMPLING_ARGS[@]}" \
    "${GEOMETRY_ARGS[@]}" \
    "${SPLIT_ARGS[@]}"
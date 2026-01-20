#!/bin/bash

# locate directory of script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# infer script path and other paths
PROJECT_ROOT="$SCRIPT_DIR/../../.."
SRC_DIR="$PROJECT_ROOT/src"

export PYTHONPATH="$SRC_DIR:$PYTHONPATH"

ROOT_PATH="/run/determined/NAS1/public/lixinyuan/interleaved-co3d"
OUTPUT_DIR="$PROJECT_ROOT/data/questions/task4_metadata_v1"
# OUTPUT_DIR="$PROJECT_ROOT/test_data"

FILTER_PATH="$PROJECT_ROOT/data/filter_log_v4_pca"

mkdir -p "$OUTPUT_DIR"




# running configs
IMAGE_PREFIX="data/raw_images_v3"
# empty string represents all categories
CATEGORY=""
NUM_SAMPLES=3

NUM_FRAMES=4
MIN_INTERVAL=20.0
MAX_INTERVAL=30.0
MAX_ANGLE=120.0

NUM_POINTS=4
MIN_DIST=50
RADIUS=6
FONT_SIZE=20

TRAIN_RATIO=0.9
VAL_RATIO=0.05
TEST_RATIO=0.05
MAX_ITEMS=5000

SEED=42



PATH_ARGS=(
    --root_path "$ROOT_PATH"
    --output_dir "$OUTPUT_DIR"
    --image_prefix "$IMAGE_PREFIX"
    --filter_path "$FILTER_PATH"
)

DATA_ARGS=(
    --category "$CATEGORY"
    --num_samples "$NUM_SAMPLES"
    --num_frames "$NUM_FRAMES"
    --min_interval "$MIN_INTERVAL"
    --max_interval "$MAX_INTERVAL"
    --max_angle "$MAX_ANGLE"
    --seed "$SEED"
)

SPLIT_ARGS=(
    --train_ratio "$TRAIN_RATIO"
    --val_ratio "$VAL_RATIO"
    --test_ratio "$TEST_RATIO"
    --max_items "$MAX_ITEMS"
)

DRAW_ARGS=(
    --num_points "$NUM_POINTS"
    --min_dist "$MIN_DIST"
    --radius "$RADIUS"
    --font_size "$FONT_SIZE"
)



python -m action_state.gen_task4 \
    "${PATH_ARGS[@]}" \
    "${DATA_ARGS[@]}" \
    "${SPLIT_ARGS[@]}" \
    "${DRAW_ARGS[@]}"
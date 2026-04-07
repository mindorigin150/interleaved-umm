#!/bin/bash
# 持续监控并运行深度估计，只处理已传输完成的 category。
# run_depth_estimation.py 没有 --categories 参数，所以用临时符号链接目录来过滤。
# 每轮结束后等待并重新扫描，直到连续 3 次无新序列需要处理时退出。
#
# 用法: bash scripts/watch_depth.sh [额外参数传递给 run_depth_estimation.py]
# 例如: bash scripts/watch_depth.sh --model_path /path/to/model --num_gpus 8

set -euo pipefail
cd "$(dirname "$0")/.."

DONE_LOG="/data1/interleaved-umm/original/transfer_done.log"
DATA_ROOT="data/original"
FILTERED_ROOT=".filtered_depth_root"  # 临时符号链接目录
INTERVAL=60
MAX_IDLE_ROUNDS=3

idle_rounds=0
round=0

cleanup() {
    rm -rf "$FILTERED_ROOT"
}
trap cleanup EXIT

while true; do
    round=$((round + 1))

    if [ ! -f "$DONE_LOG" ]; then
        echo "[watch] transfer_done.log 不存在，等待 ${INTERVAL}s..."
        sleep "$INTERVAL"
        continue
    fi

    # 读取已传输完成的 categories，创建符号链接目录
    rm -rf "$FILTERED_ROOT"
    mkdir -p "$FILTERED_ROOT"

    link_count=0
    while IFS= read -r category; do
        [ -z "$category" ] && continue
        src="$(realpath "$DATA_ROOT/$category" 2>/dev/null || true)"
        if [ -d "$src" ]; then
            ln -s "$src" "$FILTERED_ROOT/$category"
            link_count=$((link_count + 1))
        fi
    done < "$DONE_LOG"

    if [ "$link_count" -eq 0 ]; then
        echo "[watch] 无可用 category，等待 ${INTERVAL}s..."
        sleep "$INTERVAL"
        continue
    fi

    echo ""
    echo "=========================================="
    echo "[watch] 第 ${round} 轮 | $(date '+%Y-%m-%d %H:%M:%S')"
    echo "[watch] 已完成传输的 categories: ${link_count} 个"
    echo "=========================================="

    # 运行深度估计（只处理已传输完成的 categories）
    # 脚本内部会自动跳过已完成的序列（depth 文件数 == image 文件数）
    python scripts/run_depth_estimation.py \
        --data_root "$FILTERED_ROOT" \
        "$@" 2>&1 | tee /dev/stderr | grep -q "Nothing to do" && found_nothing=true || found_nothing=false

    if $found_nothing; then
        idle_rounds=$((idle_rounds + 1))
        echo "[watch] 本轮无新序列需要处理 (连续空闲 ${idle_rounds}/${MAX_IDLE_ROUNDS})"
    else
        idle_rounds=0
    fi

    if [ "$idle_rounds" -ge "$MAX_IDLE_ROUNDS" ]; then
        echo "[watch] 连续 ${MAX_IDLE_ROUNDS} 轮无新工作，退出。"
        break
    fi

    echo "[watch] 等待 ${INTERVAL}s 后重新扫描..."
    sleep "$INTERVAL"
done

cleanup
echo "[watch] 深度估计监控结束。"

#!/bin/bash
# 持续监控并运行 mask 生成，只处理已传输完成的 category。
# 每轮结束后等待并重新扫描，直到连续 3 次无新序列需要处理时退出。
#
# 用法: bash scripts/watch_masks.sh [额外参数传递给 generate_masks_video.py]
# 例如: bash scripts/watch_masks.sh --num-gpus 4 --checkpoint /path/to/model

set -euo pipefail
cd "$(dirname "$0")/.."

DONE_LOG="/data1/interleaved-umm/original/transfer_done.log"
DATA_ROOT="data/original"
INTERVAL=60          # 每轮间隔秒数
MAX_IDLE_ROUNDS=3    # 连续无新工作的轮数，达到后退出

idle_rounds=0
round=0

while true; do
    round=$((round + 1))

    # 读取已传输完成的 categories
    if [ ! -f "$DONE_LOG" ]; then
        echo "[watch] transfer_done.log 不存在，等待 ${INTERVAL}s..."
        sleep "$INTERVAL"
        continue
    fi

    CATEGORIES=$(tr '\n' ',' < "$DONE_LOG" | sed 's/,$//')
    if [ -z "$CATEGORIES" ]; then
        echo "[watch] transfer_done.log 为空，等待 ${INTERVAL}s..."
        sleep "$INTERVAL"
        continue
    fi

    echo ""
    echo "=========================================="
    echo "[watch] 第 ${round} 轮 | $(date '+%Y-%m-%d %H:%M:%S')"
    echo "[watch] 已完成传输的 categories: ${CATEGORIES}"
    echo "=========================================="

    # 运行 mask 生成（只处理已传输完成的 categories）
    # 脚本内部会自动跳过已有 masks/ 的序列
    python scripts/generate_masks_video.py \
        --data-root "$DATA_ROOT" \
        --categories "$CATEGORIES" \
        "$@" 2>&1 | tee /dev/stderr | grep -q "没有找到任何待处理的序列" && found_nothing=true || found_nothing=false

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

echo "[watch] mask 生成监控结束。"

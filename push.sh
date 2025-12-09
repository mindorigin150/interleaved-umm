#!/bin/bash

# --- 配置 ---
# 从命令行参数获取远程仓库和分支名，如果未提供则使用默认值
REMOTE=${1:-origin}
BRANCH=${2:-main}
WAIT_SECONDS=5

# --- 颜色代码 ---
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # 无颜色

# --- 主逻辑 ---
echo -e "${YELLOW}目标: git push ${REMOTE} ${BRANCH}${NC}"
echo "如果推送失败，脚本将每隔 ${WAIT_SECONDS} 秒自动重试。"
echo "您可以随时按 Ctrl+C 来终止脚本。"
echo "----------------------------------------"

while ! git push "${REMOTE}" "${BRANCH}"
do
    echo -e "${RED}Push 失败。${YELLOW}网络可能不稳定或存在其他问题。${NC}"
    echo -e "${YELLOW}将在 ${WAIT_SECONDS} 秒后重试...${NC}"
    sleep $WAIT_SECONDS
    echo "----------------------------------------"
    echo "正在重试: git push ${REMOTE} ${BRANCH}"
done

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}成功！git push ${REMOTE} ${BRANCH} 已完成。${NC}"
echo -e "${GREEN}========================================${NC}"

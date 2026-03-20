#!/usr/bin/env bash
# =============================================================
# 清理脚本 - 清理训练产物和临时文件
# Usage:
#   ./scripts/clean.sh             # 清理日志和临时文件
#   ./scripts/clean.sh --all       # 清理所有产物（含模型）
# =============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

CLEAN_ALL=false

for arg in "$@"; do
    case $arg in
        --all)
            CLEAN_ALL=true
            shift
            ;;
    esac
done

echo "============================================================="
echo " PyTorch Demo - 清理"
echo "============================================================="

# 清理 Python 缓存
echo "[1] 清理 Python 缓存..."
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find . -type f -name "*.pyc" -delete 2>/dev/null || true
find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true

# 清理日志
echo "[2] 清理日志文件..."
rm -rf logs/*

# 清理 TensorBoard 事件
echo "[3] 清理 TensorBoard 事件..."
find . -name "events.out.tfevents.*" -delete 2>/dev/null || true

# 清理输出
echo "[4] 清理输出目录..."
rm -rf outputs/*

if [ "$CLEAN_ALL" = true ]; then
    echo "[5] 清理所有模型检查点..."
    rm -rf checkpoints/*
    echo "[6] 清理导出模型..."
    rm -rf exports/*
    echo "[7] 清理下载数据..."
    rm -rf data/*
fi

echo ""
echo "============================================================="
echo " 清理完成!"
if [ "$CLEAN_ALL" = true ]; then
    echo " (已清理所有产物，包括模型和数据)"
fi
echo "============================================================="

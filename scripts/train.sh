#!/usr/bin/env bash
# =============================================================
# 训练脚本
# Usage:
#   ./scripts/train.sh                          # 使用默认配置
#   ./scripts/train.sh --epochs 100 --lr 0.01   # 覆盖参数
#   GPU=0,1 ./scripts/train.sh                  # 指定 GPU
# =============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# ---- 默认参数 ----
CONFIG="${CONFIG:-configs/train_config.yaml}"
GPU="${GPU:-0}"
EXTRA_ARGS="${@}"

echo "============================================================="
echo " PyTorch Demo - 训练"
echo "============================================================="
echo " 配置文件: $CONFIG"
echo " GPU:      $GPU"
echo " 额外参数: $EXTRA_ARGS"
echo "============================================================="

# 检查虚拟环境
if [ -d ".venv" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
    echo "激活虚拟环境..."
    source .venv/bin/activate
fi

# 创建必要目录
mkdir -p checkpoints logs data

# 设置 CUDA 设备
export CUDA_VISIBLE_DEVICES="$GPU"

# 启动训练
echo ""
echo "开始训练..."
echo ""

python train.py \
    --config "$CONFIG" \
    --gpu "$GPU" \
    $EXTRA_ARGS

echo ""
echo "============================================================="
echo " 训练完成!"
echo "============================================================="

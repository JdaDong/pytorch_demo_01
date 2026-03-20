#!/usr/bin/env bash
# =============================================================
# 分布式训练脚本 (多GPU DDP)
# Usage:
#   ./scripts/train_distributed.sh              # 默认所有GPU
#   NPROC=2 ./scripts/train_distributed.sh      # 指定GPU数量
# =============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# ---- 参数 ----
CONFIG="${CONFIG:-configs/train_config.yaml}"
NPROC="${NPROC:-$(python3 -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo 1)}"
MASTER_PORT="${MASTER_PORT:-29500}"
EXTRA_ARGS="${@}"

echo "============================================================="
echo " PyTorch Demo - 分布式训练 (DDP)"
echo "============================================================="
echo " 配置文件:  $CONFIG"
echo " GPU 数量:  $NPROC"
echo " Master 端口: $MASTER_PORT"
echo "============================================================="

# 检查虚拟环境
if [ -d ".venv" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
    source .venv/bin/activate
fi

mkdir -p checkpoints logs data

# 使用 torchrun 启动分布式训练
torchrun \
    --nproc_per_node="$NPROC" \
    --master_port="$MASTER_PORT" \
    train.py \
    --config "$CONFIG" \
    $EXTRA_ARGS

echo ""
echo "============================================================="
echo " 分布式训练完成!"
echo "============================================================="

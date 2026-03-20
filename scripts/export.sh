#!/usr/bin/env bash
# =============================================================
# 模型导出脚本
# Usage:
#   ./scripts/export.sh                           # 默认导出 ONNX
#   FORMAT=torchscript ./scripts/export.sh        # 导出 TorchScript
# =============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# ---- 参数 ----
CHECKPOINT="${CHECKPOINT:-checkpoints/cifar10_resnet/best_model.pth}"
FORMAT="${FORMAT:-onnx}"
MODEL_NAME="${MODEL_NAME:-resnet18}"
NUM_CLASSES="${NUM_CLASSES:-10}"
OUTPUT="${OUTPUT:-}"

echo "============================================================="
echo " PyTorch Demo - 模型导出"
echo "============================================================="
echo " 检查点:  $CHECKPOINT"
echo " 导出格式: $FORMAT"
echo " 模型名称: $MODEL_NAME"
echo "============================================================="

# 检查虚拟环境
if [ -d ".venv" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
    source .venv/bin/activate
fi

# 检查检查点
if [ ! -f "$CHECKPOINT" ]; then
    echo "错误: 检查点文件不存在: $CHECKPOINT"
    echo "请先运行训练: ./scripts/train.sh"
    exit 1
fi

mkdir -p exports

CMD="python export_model.py \
    --checkpoint $CHECKPOINT \
    --format $FORMAT \
    --model-name $MODEL_NAME \
    --num-classes $NUM_CLASSES"

if [ -n "$OUTPUT" ]; then
    CMD="$CMD --output $OUTPUT"
fi

eval $CMD

echo ""
echo "============================================================="
echo " 导出完成! 模型已保存至 ./exports/"
echo "============================================================="

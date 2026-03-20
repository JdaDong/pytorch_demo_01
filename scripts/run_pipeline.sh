#!/usr/bin/env bash
# =============================================================
# 完整流水线脚本 - 从训练到推理的一键执行
# Usage:
#   ./scripts/run_pipeline.sh
#   EPOCHS=20 MODEL=simple_cnn ./scripts/run_pipeline.sh
# =============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# ---- 参数 ----
EPOCHS="${EPOCHS:-30}"
MODEL="${MODEL:-resnet18}"
BATCH_SIZE="${BATCH_SIZE:-128}"
LR="${LR:-0.1}"
EXP_NAME="${EXP_NAME:-pipeline_run}"

echo "============================================================="
echo " PyTorch Demo - 完整流水线"
echo "============================================================="
echo " 模型:       $MODEL"
echo " Epochs:     $EPOCHS"
echo " Batch Size: $BATCH_SIZE"
echo " 学习率:     $LR"
echo " 实验名:     $EXP_NAME"
echo "============================================================="

# 检查虚拟环境
if [ -d ".venv" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
    source .venv/bin/activate
fi

# ---- Step 1: 训练 ----
echo ""
echo ">>> [Step 1/4] 开始训练..."
echo ""

python train.py \
    --config configs/train_config.yaml \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --lr "$LR" \
    --model "$MODEL" \
    --exp-name "$EXP_NAME"

# ---- Step 2: 测试集评估 ----
echo ""
echo ">>> [Step 2/4] 测试集评估..."
echo ""

python inference.py \
    --config configs/inference_config.yaml \
    --mode eval \
    --checkpoint "checkpoints/${EXP_NAME}/best_model.pth" \
    --output "outputs/${EXP_NAME}_eval_results.json"

# ---- Step 3: 导出 ONNX ----
echo ""
echo ">>> [Step 3/4] 导出 ONNX 模型..."
echo ""

python export_model.py \
    --checkpoint "checkpoints/${EXP_NAME}/best_model.pth" \
    --format onnx \
    --model-name "$MODEL" \
    --output "exports/${EXP_NAME}_model.onnx"

# ---- Step 4: 导出 TorchScript ----
echo ""
echo ">>> [Step 4/4] 导出 TorchScript 模型..."
echo ""

python export_model.py \
    --checkpoint "checkpoints/${EXP_NAME}/best_model.pth" \
    --format torchscript \
    --model-name "$MODEL" \
    --output "exports/${EXP_NAME}_model.pt"

echo ""
echo "============================================================="
echo " 🎉 流水线执行完成!"
echo ""
echo " 产出物:"
echo "   - 训练检查点:  checkpoints/${EXP_NAME}/"
echo "   - 评估结果:    outputs/${EXP_NAME}_eval_results.json"
echo "   - ONNX 模型:   exports/${EXP_NAME}_model.onnx"
echo "   - TorchScript: exports/${EXP_NAME}_model.pt"
echo "   - 训练日志:    logs/${EXP_NAME}/"
echo "============================================================="

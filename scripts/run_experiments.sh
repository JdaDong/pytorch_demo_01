#!/usr/bin/env bash
# =============================================================
# 实验对比脚本 - 运行多个实验进行对比
# Usage:
#   ./scripts/run_experiments.sh
# =============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

EPOCHS="${EPOCHS:-30}"
GPU="${GPU:-0}"

echo "============================================================="
echo " PyTorch Demo - 多实验对比"
echo "============================================================="

# 检查虚拟环境
if [ -d ".venv" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
    source .venv/bin/activate
fi

export CUDA_VISIBLE_DEVICES="$GPU"

# ---- 实验列表 ----
declare -a EXPERIMENTS=(
    "resnet18_baseline:resnet18:0.1:sgd"
    "resnet18_adamw:resnet18:0.001:adamw"
    "simple_cnn_baseline:simple_cnn:0.01:adam"
)

RESULTS_FILE="outputs/experiment_comparison.txt"
mkdir -p outputs

echo "实验数量: ${#EXPERIMENTS[@]}" | tee "$RESULTS_FILE"
echo "每个实验训练 $EPOCHS 个 Epochs" | tee -a "$RESULTS_FILE"
echo "" | tee -a "$RESULTS_FILE"

for exp_str in "${EXPERIMENTS[@]}"; do
    IFS=':' read -r exp_name model lr optimizer <<< "$exp_str"

    echo "============================================================="
    echo " 实验: $exp_name"
    echo "   模型: $model | 学习率: $lr | 优化器: $optimizer"
    echo "============================================================="

    python train.py \
        --config configs/train_config.yaml \
        --model "$model" \
        --lr "$lr" \
        --epochs "$EPOCHS" \
        --exp-name "$exp_name" \
        2>&1 | tee -a "logs/${exp_name}_stdout.log"

    # 评估
    if [ -f "checkpoints/${exp_name}/best_model.pth" ]; then
        python inference.py \
            --config configs/inference_config.yaml \
            --mode eval \
            --checkpoint "checkpoints/${exp_name}/best_model.pth" \
            --output "outputs/${exp_name}_eval.json"

        echo "实验 $exp_name 完成 ✓" | tee -a "$RESULTS_FILE"
    else
        echo "实验 $exp_name 失败 ✗" | tee -a "$RESULTS_FILE"
    fi

    echo "" | tee -a "$RESULTS_FILE"
done

echo "============================================================="
echo " 所有实验完成! 结果见: $RESULTS_FILE"
echo " TensorBoard: tensorboard --logdir logs/"
echo "============================================================="

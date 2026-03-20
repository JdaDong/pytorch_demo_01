#!/usr/bin/env bash
# =============================================================
# 推理/评估脚本
# Usage:
#   ./scripts/inference.sh                                    # 测试集评估
#   ./scripts/inference.sh --mode single --image img.png      # 单张推理
#   ./scripts/inference.sh --mode batch --input-dir ./images  # 批量推理
# =============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# ---- 默认参数 ----
CONFIG="${CONFIG:-configs/inference_config.yaml}"
MODE="${MODE:-eval}"
CHECKPOINT="${CHECKPOINT:-}"
EXTRA_ARGS="${@}"

echo "============================================================="
echo " PyTorch Demo - 推理/评估"
echo "============================================================="
echo " 配置文件: $CONFIG"
echo " 推理模式: $MODE"
echo "============================================================="

# 检查虚拟环境
if [ -d ".venv" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
    source .venv/bin/activate
fi

mkdir -p outputs

# 构建命令
CMD="python inference.py --config $CONFIG --mode $MODE"

if [ -n "$CHECKPOINT" ]; then
    CMD="$CMD --checkpoint $CHECKPOINT"
fi

CMD="$CMD $EXTRA_ARGS"

echo "执行命令: $CMD"
echo ""

eval $CMD

echo ""
echo "============================================================="
echo " 推理完成! 结果已保存至 ./outputs/"
echo "============================================================="

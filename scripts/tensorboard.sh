#!/usr/bin/env bash
# =============================================================
# 启动 TensorBoard 可视化
# Usage:
#   ./scripts/tensorboard.sh                    # 默认端口 6006
#   PORT=6007 ./scripts/tensorboard.sh          # 自定义端口
# =============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

PORT="${PORT:-6006}"
LOG_DIR="${LOG_DIR:-./logs}"

echo "============================================================="
echo " PyTorch Demo - TensorBoard"
echo "============================================================="
echo " 日志目录: $LOG_DIR"
echo " 端口:     $PORT"
echo " 地址:     http://localhost:$PORT"
echo "============================================================="

# 检查虚拟环境
if [ -d ".venv" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
    source .venv/bin/activate
fi

# 检查 TensorBoard
if ! command -v tensorboard &> /dev/null; then
    echo "安装 TensorBoard..."
    pip install tensorboard
fi

# 启动
tensorboard --logdir="$LOG_DIR" --port="$PORT" --bind_all

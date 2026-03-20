#!/usr/bin/env bash
# =============================================================
# 环境安装脚本
# 创建虚拟环境并安装依赖
# =============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "============================================================="
echo " PyTorch Demo - 环境安装"
echo "============================================================="

# Python 版本检查
PYTHON_CMD="${PYTHON_CMD:-python3}"
echo "[1/4] 检查 Python 版本..."
$PYTHON_CMD --version || {
    echo "错误: 未找到 Python3，请先安装 Python >= 3.8"
    exit 1
}

# 创建虚拟环境
VENV_DIR="${VENV_DIR:-.venv}"
echo "[2/4] 创建虚拟环境: $VENV_DIR"
if [ ! -d "$VENV_DIR" ]; then
    $PYTHON_CMD -m venv "$VENV_DIR"
    echo "  虚拟环境已创建"
else
    echo "  虚拟环境已存在，跳过创建"
fi

# 激活虚拟环境
echo "[3/4] 激活虚拟环境..."
source "$VENV_DIR/bin/activate"

# 升级 pip
pip install --upgrade pip -q

# 安装依赖
echo "[4/4] 安装项目依赖..."
pip install -r requirements.txt

echo ""
echo "============================================================="
echo " 环境安装完成!"
echo " 激活虚拟环境: source $VENV_DIR/bin/activate"
echo "============================================================="

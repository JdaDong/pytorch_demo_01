#!/usr/bin/env bash
# =============================================================
# 环境检查脚本 - 验证 PyTorch 和 GPU 环境
# =============================================================

set -euo pipefail

echo "============================================================="
echo " PyTorch Demo - 环境检查"
echo "============================================================="

echo ""
echo ">>> 系统信息"
echo "  OS: $(uname -s) $(uname -r)"
echo "  Arch: $(uname -m)"

echo ""
echo ">>> Python 信息"
python3 -c "
import sys
print(f'  Python: {sys.version}')
print(f'  路径:   {sys.executable}')
"

echo ""
echo ">>> PyTorch 信息"
python3 -c "
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA 可用: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  CUDA 版本: {torch.version.cuda}')
    print(f'  cuDNN 版本: {torch.backends.cudnn.version()}')
    print(f'  GPU 数量: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        mem = props.total_mem / (1024**3)
        print(f'  GPU {i}: {props.name} ({mem:.1f} GB)')
else:
    print('  (将使用 CPU 模式)')

# MPS (Apple Silicon)
if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print(f'  MPS 可用: True (Apple Silicon)')
"

echo ""
echo ">>> 关键依赖"
python3 -c "
packages = [
    'torchvision', 'numpy', 'yaml', 'tensorboard',
    'tqdm', 'PIL', 'sklearn', 'matplotlib'
]
for pkg in packages:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, '__version__', 'N/A')
        print(f'  {pkg}: {ver}')
    except ImportError:
        print(f'  {pkg}: ❌ 未安装')
"

echo ""
echo ">>> GPU 内存测试"
python3 -c "
import torch
if torch.cuda.is_available():
    # 简单 GPU 运算测试
    x = torch.randn(1000, 1000, device='cuda')
    y = torch.mm(x, x)
    print(f'  GPU 运算测试通过 ✓')
    mem_alloc = torch.cuda.memory_allocated() / (1024**2)
    mem_cached = torch.cuda.memory_reserved() / (1024**2)
    print(f'  已分配显存: {mem_alloc:.1f} MB')
    print(f'  缓存显存:   {mem_cached:.1f} MB')
    torch.cuda.empty_cache()
else:
    x = torch.randn(1000, 1000)
    y = torch.mm(x, x)
    print(f'  CPU 运算测试通过 ✓')
"

echo ""
echo "============================================================="
echo " 环境检查完成!"
echo "============================================================="

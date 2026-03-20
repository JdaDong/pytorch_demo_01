# PyTorch 工程化 Demo

一个完整的 PyTorch 工程化项目模板，包含训练、推理、模型导出等完整流程，以及配套的 Shell 脚本。

## 📁 项目结构

```
pytorch_demo_01/
├── configs/                    # 配置文件
│   ├── train_config.yaml       # 训练配置
│   └── inference_config.yaml   # 推理配置
├── scripts/                    # Shell 脚本
│   ├── setup_env.sh            # 环境安装
│   ├── check_env.sh            # 环境检查
│   ├── train.sh                # 训练脚本
│   ├── train_distributed.sh    # 分布式训练 (DDP)
│   ├── inference.sh            # 推理/评估
│   ├── export.sh               # 模型导出
│   ├── run_pipeline.sh         # 完整流水线
│   ├── run_experiments.sh      # 多实验对比
│   ├── tensorboard.sh          # TensorBoard 可视化
│   └── clean.sh                # 清理产物
├── src/                        # 源代码
│   ├── data/                   # 数据模块
│   │   ├── dataset.py          # 数据集加载
│   │   └── transforms.py       # 数据增强
│   ├── models/                 # 模型模块
│   │   ├── resnet.py           # ResNet 实现
│   │   ├── simple_cnn.py       # 简单 CNN
│   │   └── model_factory.py    # 模型工厂
│   ├── utils/                  # 工具模块
│   │   ├── logger.py           # 日志工具
│   │   ├── metrics.py          # 评估指标
│   │   └── helpers.py          # 通用辅助函数
│   ├── trainer.py              # 训练器
│   └── inferencer.py           # 推理器
├── train.py                    # 训练入口
├── inference.py                # 推理入口
├── export_model.py             # 模型导出入口
├── requirements.txt            # Python 依赖
└── README.md
```

## 🚀 快速开始

### 1. 环境安装

```bash
# 一键安装（创建虚拟环境 + 安装依赖）
bash scripts/setup_env.sh

# 激活虚拟环境
source .venv/bin/activate

# 检查环境
bash scripts/check_env.sh
```

### 2. 训练模型

```bash
# 使用默认配置训练
bash scripts/train.sh

# 自定义参数
bash scripts/train.sh --epochs 100 --lr 0.01 --model resnet18

# 指定 GPU
GPU=0 bash scripts/train.sh

# 直接使用 Python
python train.py --config configs/train_config.yaml --epochs 50
```

### 3. 推理评估

```bash
# 在测试集上评估
bash scripts/inference.sh

# 单张图片推理
bash scripts/inference.sh --mode single --image path/to/image.png

# 批量推理
bash scripts/inference.sh --mode batch --input-dir ./test_images

# 指定模型权重
CHECKPOINT=checkpoints/cifar10_resnet/best_model.pth bash scripts/inference.sh
```

### 4. 模型导出

```bash
# 导出 ONNX
bash scripts/export.sh

# 导出 TorchScript
FORMAT=torchscript bash scripts/export.sh
```

### 5. 完整流水线

```bash
# 一键执行: 训练 → 评估 → 导出
bash scripts/run_pipeline.sh

# 自定义参数
EPOCHS=50 MODEL=resnet18 bash scripts/run_pipeline.sh
```

### 6. 多实验对比

```bash
# 运行预设的多组实验
bash scripts/run_experiments.sh
```

### 7. TensorBoard 可视化

```bash
bash scripts/tensorboard.sh
# 访问 http://localhost:6006
```

### 8. 清理产物

```bash
# 清理日志和临时文件
bash scripts/clean.sh

# 清理所有（包括模型和数据）
bash scripts/clean.sh --all
```

## ⚙️ 配置说明

训练配置文件 `configs/train_config.yaml` 支持以下设置：

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `model.name` | 模型名称 | `resnet18` |
| `train.epochs` | 训练轮数 | `50` |
| `train.batch_size` | 批大小 | `128` |
| `train.learning_rate` | 学习率 | `0.1` |
| `train.optimizer` | 优化器 | `sgd` |
| `train.scheduler` | 学习率调度 | `cosine` |
| `device.use_amp` | 混合精度 | `true` |

## 🏗️ 特性

- ✅ **模块化设计**: 数据、模型、训练、推理解耦
- ✅ **YAML 配置管理**: 灵活的配置系统，支持命令行覆盖
- ✅ **混合精度训练**: AMP 自动混合精度加速
- ✅ **学习率预热**: Warmup + Cosine/Step/MultiStep 调度
- ✅ **TensorBoard 可视化**: 训练过程实时监控
- ✅ **模型导出**: 支持 ONNX 和 TorchScript
- ✅ **恢复训练**: 断点续训支持
- ✅ **多 GPU 支持**: DataParallel 和 DDP
- ✅ **完整 Shell 脚本**: 训练、推理、导出、清理一键操作
- ✅ **实验管理**: 多实验对比和结果追踪
# pytorch_demo_01

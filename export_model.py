"""
模型导出脚本 - 导出为 ONNX / TorchScript 格式

Usage:
    python export_model.py --checkpoint checkpoints/cifar10_resnet/best_model.pth \
                           --format onnx --output exports/model.onnx
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import build_model
from src.utils import setup_logger


def parse_args():
    parser = argparse.ArgumentParser(description="模型导出脚本")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型检查点路径")
    parser.add_argument(
        "--format", type=str, default="onnx", choices=["onnx", "torchscript"],
        help="导出格式"
    )
    parser.add_argument("--output", type=str, default=None, help="输出文件路径")
    parser.add_argument("--model-name", type=str, default="resnet18", help="模型名称")
    parser.add_argument("--num-classes", type=int, default=10, help="分类数")
    parser.add_argument("--input-size", type=int, nargs=2, default=[32, 32], help="输入尺寸")
    parser.add_argument("--batch-size", type=int, default=1, help="导出时的 batch size")

    return parser.parse_args()


def export_onnx(model, dummy_input, output_path, logger):
    """导出 ONNX 格式"""
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )
    logger.info(f"ONNX 模型已导出至: {output_path}")

    # 验证
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        logger.info("ONNX 模型验证通过 ✓")
    except ImportError:
        logger.warning("未安装 onnx 包，跳过验证")
    except Exception as e:
        logger.error(f"ONNX 模型验证失败: {e}")


def export_torchscript(model, dummy_input, output_path, logger):
    """导出 TorchScript 格式"""
    traced_model = torch.jit.trace(model, dummy_input)
    traced_model.save(output_path)
    logger.info(f"TorchScript 模型已导出至: {output_path}")

    # 验证
    loaded_model = torch.jit.load(output_path)
    with torch.no_grad():
        output = loaded_model(dummy_input)
    logger.info(f"TorchScript 模型验证通过 ✓ (输出形状: {output.shape})")


def main():
    args = parse_args()
    logger = setup_logger(log_dir="./logs")

    # 构建模型
    model = build_model(args.model_name, num_classes=args.num_classes)

    # 加载权重
    if os.path.exists(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"已加载模型权重: {args.checkpoint}")
    else:
        logger.error(f"检查点文件不存在: {args.checkpoint}")
        sys.exit(1)

    model.eval()

    # 创建 dummy input
    h, w = args.input_size
    dummy_input = torch.randn(args.batch_size, 3, h, w)

    # 确定输出路径
    if args.output is None:
        os.makedirs("exports", exist_ok=True)
        ext = ".onnx" if args.format == "onnx" else ".pt"
        args.output = f"exports/{args.model_name}{ext}"

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # 导出
    if args.format == "onnx":
        export_onnx(model, dummy_input, args.output, logger)
    elif args.format == "torchscript":
        export_torchscript(model, dummy_input, args.output, logger)

    # 文件大小
    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    logger.info(f"导出文件大小: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()

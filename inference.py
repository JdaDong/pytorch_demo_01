"""
推理/评估入口脚本

Usage:
    # 在测试集上评估
    python inference.py --config configs/inference_config.yaml --mode eval

    # 对单张图片推理
    python inference.py --config configs/inference_config.yaml --mode single --image path/to/image.png

    # 对目录中的图片批量推理
    python inference.py --config configs/inference_config.yaml --mode batch --input-dir path/to/images
"""

import argparse
import glob
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.inferencer import Inferencer
from src.data import get_test_dataloader
from src.utils import setup_logger, load_config, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="PyTorch 推理/评估脚本")
    parser.add_argument(
        "--config", type=str, default="configs/inference_config.yaml",
        help="配置文件路径"
    )
    parser.add_argument(
        "--mode", type=str, default="eval",
        choices=["eval", "single", "batch"],
        help="推理模式: eval(测试集评估), single(单张推理), batch(批量推理)"
    )
    parser.add_argument("--image", type=str, default=None, help="单张推理的图片路径")
    parser.add_argument("--input-dir", type=str, default=None, help="批量推理的图片目录")
    parser.add_argument("--output", type=str, default=None, help="结果输出路径")
    parser.add_argument("--checkpoint", type=str, default=None, help="模型权重路径")

    return parser.parse_args()


def main():
    args = parse_args()

    # 加载配置
    config = load_config(args.config)

    # 命令行参数覆盖
    if args.checkpoint:
        config["model"]["checkpoint_path"] = args.checkpoint

    # 初始化日志
    logger = setup_logger(log_dir="./logs")
    logger.info(f"推理模式: {args.mode}")

    set_seed(42)

    # 初始化推理器
    inferencer = Inferencer(config)

    if args.mode == "eval":
        # ---- 测试集评估 ----
        eval_cfg = config.get("eval", {})
        test_loader = get_test_dataloader(
            dataset_name=eval_cfg.get("dataset", "cifar10"),
            data_dir=eval_cfg.get("data_dir", "./data"),
            batch_size=config.get("inference", {}).get("batch_size", 64),
            num_workers=eval_cfg.get("num_workers", 4),
        )
        results = inferencer.evaluate_dataset(test_loader)

        # 保存评估结果
        output_path = args.output or "./outputs/eval_results.json"
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"评估结果已保存至: {output_path}")

    elif args.mode == "single":
        # ---- 单张图片推理 ----
        if not args.image:
            logger.error("单张推理模式需要指定 --image 参数")
            sys.exit(1)

        result = inferencer.predict_single(args.image)
        logger.info(f"推理结果:")
        logger.info(f"  图片: {result['image_path']}")
        logger.info(f"  预测类别: {result['predicted_class']}")
        logger.info(f"  置信度: {result['confidence']:.4f}")
        logger.info(f"  Top-5:")
        for item in result["top5"]:
            logger.info(f"    {item['class']}: {item['probability']:.4f}")

        if args.output:
            inferencer.save_results([result], args.output)

    elif args.mode == "batch":
        # ---- 批量推理 ----
        input_dir = args.input_dir or config.get("inference", {}).get("input_dir", "./data/test_images")
        if not os.path.isdir(input_dir):
            logger.error(f"图片目录不存在: {input_dir}")
            sys.exit(1)

        # 搜集所有图片
        image_extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
        image_paths = []
        for ext in image_extensions:
            image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
            image_paths.extend(glob.glob(os.path.join(input_dir, "**", ext), recursive=True))

        image_paths = sorted(set(image_paths))
        logger.info(f"找到 {len(image_paths)} 张图片")

        if not image_paths:
            logger.warning("未找到图片文件")
            sys.exit(0)

        results = inferencer.predict_batch(image_paths)

        # 打印摘要
        for r in results[:10]:
            logger.info(f"  {os.path.basename(r['image_path'])}: "
                       f"{r['predicted_class']} ({r['confidence']:.4f})")
        if len(results) > 10:
            logger.info(f"  ... 共 {len(results)} 条结果")

        # 保存结果
        output_path = args.output or "./outputs/batch_results.json"
        inferencer.save_results(results, output_path)


if __name__ == "__main__":
    main()

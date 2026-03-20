"""
训练入口脚本

Usage:
    python train.py --config configs/train_config.yaml
    python train.py --config configs/train_config.yaml --epochs 100 --lr 0.01
"""

import argparse
import sys
import os

import torch
import torch.nn as nn

# 将项目根目录加入 sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import build_model
from src.data import get_train_dataloader
from src.trainer import Trainer
from src.utils import (
    setup_logger,
    set_seed,
    load_config,
    load_checkpoint,
    count_parameters,
)


def parse_args():
    parser = argparse.ArgumentParser(description="PyTorch 训练脚本")
    parser.add_argument(
        "--config", type=str, default="configs/train_config.yaml",
        help="配置文件路径"
    )
    # 以下参数可覆盖配置文件中的设定
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=None, help="批大小")
    parser.add_argument("--lr", type=float, default=None, help="学习率")
    parser.add_argument("--model", type=str, default=None, help="模型名称")
    parser.add_argument("--resume", type=str, default=None, help="恢复训练的检查点路径")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--gpu", type=str, default=None, help="GPU ID，如 '0' 或 '0,1'")
    parser.add_argument("--exp-name", type=str, default=None, help="实验名称")

    return parser.parse_args()


def build_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """构建优化器"""
    train_cfg = config.get("train", {})
    opt_name = train_cfg.get("optimizer", "sgd").lower()
    lr = train_cfg.get("learning_rate", 0.1)
    wd = train_cfg.get("weight_decay", 1e-4)

    if opt_name == "sgd":
        momentum = train_cfg.get("momentum", 0.9)
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=wd
        )
    elif opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    else:
        raise ValueError(f"不支持的优化器: {opt_name}")


def build_scheduler(optimizer, config: dict, num_epochs: int):
    """构建学习率调度器"""
    train_cfg = config.get("train", {})
    scheduler_name = train_cfg.get("scheduler", "cosine").lower()
    warmup_epochs = train_cfg.get("warmup_epochs", 0)

    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs - warmup_epochs
        )
    elif scheduler_name == "step":
        step_size = train_cfg.get("step_size", 30)
        gamma = train_cfg.get("gamma", 0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=step_size, gamma=gamma
        )
    elif scheduler_name == "multistep":
        milestones = train_cfg.get("milestones", [30, 60, 90])
        gamma = train_cfg.get("gamma", 0.1)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=milestones, gamma=gamma
        )
    else:
        return None

    # 学习率预热
    if warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, total_iters=warmup_epochs
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, scheduler],
            milestones=[warmup_epochs],
        )

    return scheduler


def main():
    args = parse_args()

    # 加载配置
    config = load_config(args.config)

    # 命令行参数覆盖配置
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["train"]["learning_rate"] = args.lr
    if args.model is not None:
        config["model"]["name"] = args.model
    if args.seed is not None:
        config["seed"] = args.seed
    if args.exp_name is not None:
        config["experiment_name"] = args.exp_name

    # 设置随机种子
    seed = config.get("seed", 42)
    set_seed(seed)

    # 设置设备
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 初始化日志
    exp_name = config.get("experiment_name", "experiment")
    log_dir = os.path.join(config.get("save", {}).get("log_dir", "./logs"), exp_name)
    logger = setup_logger(log_dir=log_dir)

    logger.info(f"实验名称: {exp_name}")
    logger.info(f"配置文件: {args.config}")
    logger.info(f"设备: {device}")
    logger.info(f"随机种子: {seed}")

    # 构建数据
    data_cfg = config.get("data", {})
    train_cfg = config.get("train", {})
    train_loader, val_loader = get_train_dataloader(
        dataset_name=data_cfg.get("dataset", "cifar10"),
        data_dir=data_cfg.get("data_dir", "./data"),
        batch_size=train_cfg.get("batch_size", 128),
        num_workers=data_cfg.get("num_workers", 4),
        pin_memory=data_cfg.get("pin_memory", True),
    )
    logger.info(f"数据集: {data_cfg.get('dataset', 'cifar10')}")
    logger.info(f"训练集: {len(train_loader.dataset)} 样本")
    logger.info(f"验证集: {len(val_loader.dataset)} 样本")

    # 构建模型
    model_cfg = config.get("model", {})
    model = build_model(
        model_name=model_cfg.get("name", "resnet18"),
        num_classes=model_cfg.get("num_classes", 10),
    )
    model = model.to(device)

    params = count_parameters(model)
    logger.info(f"模型: {model_cfg.get('name', 'resnet18')}")
    logger.info(f"  总参数量: {params['total']:,}")
    logger.info(f"  可训练参数: {params['trainable']:,}")

    # 多GPU支持
    if torch.cuda.device_count() > 1:
        logger.info(f"使用 {torch.cuda.device_count()} 块 GPU 进行数据并行")
        model = nn.DataParallel(model)

    # 构建优化器和调度器
    num_epochs = train_cfg.get("epochs", 50)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config, num_epochs)

    # 损失函数
    label_smoothing = train_cfg.get("label_smoothing", 0.0)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    logger.info(f"优化器: {train_cfg.get('optimizer', 'sgd')}")
    logger.info(f"调度器: {train_cfg.get('scheduler', 'cosine')}")
    logger.info(f"学习率: {train_cfg.get('learning_rate', 0.1)}")
    logger.info(f"标签平滑: {label_smoothing}")

    # 恢复训练
    start_epoch = 0
    resume_path = args.resume or (
        config.get("resume", {}).get("checkpoint_path", "")
        if config.get("resume", {}).get("enabled", False)
        else ""
    )
    if resume_path and os.path.exists(resume_path):
        info = load_checkpoint(resume_path, model, optimizer, device)
        start_epoch = info["epoch"]
        logger.info(f"从 Epoch {start_epoch} 恢复训练，最优准确率: {info['best_acc']:.2f}%")

    # 开始训练
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        config=config,
        device=device,
    )

    if resume_path and os.path.exists(resume_path):
        trainer.best_acc = info["best_acc"]

    result = trainer.train(num_epochs=num_epochs, start_epoch=start_epoch)
    logger.info(f"训练结束，最优准确率: {result['best_acc']:.2f}%")


if __name__ == "__main__":
    main()

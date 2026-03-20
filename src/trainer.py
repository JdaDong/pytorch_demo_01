"""
训练器 - 封装完整的训练循环
"""

import os
import time
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.utils.metrics import AverageMeter, accuracy
from src.utils.helpers import save_checkpoint
from src.utils.logger import get_logger


class Trainer:
    """PyTorch 训练器"""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler,
        criterion: nn.Module,
        config: Dict,
        device: torch.device,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.config = config
        self.device = device

        self.logger = get_logger()

        # 混合精度
        self.use_amp = config.get("device", {}).get("use_amp", False)
        self.scaler = GradScaler() if self.use_amp else None

        # TensorBoard
        exp_name = config.get("experiment_name", "experiment")
        log_dir = os.path.join(
            config.get("save", {}).get("log_dir", "./logs"), exp_name
        )
        self.writer = SummaryWriter(log_dir=log_dir)

        # 保存路径
        self.save_dir = os.path.join(
            config.get("save", {}).get("checkpoint_dir", "./checkpoints"), exp_name
        )
        self.save_freq = config.get("save", {}).get("save_freq", 10)
        self.save_best = config.get("save", {}).get("save_best", True)

        # 跟踪指标
        self.best_acc = 0.0
        self.start_epoch = 0

    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个 epoch"""
        self.model.train()

        losses = AverageMeter("Loss")
        top1 = AverageMeter("Acc@1")
        top5 = AverageMeter("Acc@5")
        batch_time = AverageMeter("Time")

        end = time.time()

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch [{epoch}] Train",
            leave=False,
            ncols=120,
        )

        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            # 前向传播
            if self.use_amp:
                with autocast():
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
            else:
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

            # 反向传播
            self.optimizer.zero_grad()
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            # 指标更新
            acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
            batch_size = inputs.size(0)
            losses.update(loss.item(), batch_size)
            top1.update(acc1, batch_size)
            top5.update(acc5, batch_size)
            batch_time.update(time.time() - end)
            end = time.time()

            # 更新进度条
            pbar.set_postfix(
                loss=f"{losses.avg:.4f}",
                acc1=f"{top1.avg:.2f}%",
                lr=f"{self.optimizer.param_groups[0]['lr']:.6f}",
            )

        return {
            "train_loss": losses.avg,
            "train_acc1": top1.avg,
            "train_acc5": top5.avg,
        }

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """验证"""
        self.model.eval()

        losses = AverageMeter("Loss")
        top1 = AverageMeter("Acc@1")
        top5 = AverageMeter("Acc@5")

        pbar = tqdm(
            self.val_loader,
            desc=f"Epoch [{epoch}] Val",
            leave=False,
            ncols=120,
        )

        for inputs, targets in pbar:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            if self.use_amp:
                with autocast():
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
            else:
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

            acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
            batch_size = inputs.size(0)
            losses.update(loss.item(), batch_size)
            top1.update(acc1, batch_size)
            top5.update(acc5, batch_size)

        return {
            "val_loss": losses.avg,
            "val_acc1": top1.avg,
            "val_acc5": top5.avg,
        }

    def train(self, num_epochs: int, start_epoch: int = 0):
        """完整训练循环"""
        self.start_epoch = start_epoch

        self.logger.info("=" * 60)
        self.logger.info("开始训练")
        self.logger.info(f"  总 Epochs: {num_epochs}")
        self.logger.info(f"  起始 Epoch: {start_epoch}")
        self.logger.info(f"  训练集大小: {len(self.train_loader.dataset)}")
        self.logger.info(f"  验证集大小: {len(self.val_loader.dataset)}")
        self.logger.info(f"  Batch Size: {self.train_loader.batch_size}")
        self.logger.info(f"  混合精度: {self.use_amp}")
        self.logger.info("=" * 60)

        total_start = time.time()

        for epoch in range(start_epoch, num_epochs):
            epoch_start = time.time()

            # 训练
            train_metrics = self.train_one_epoch(epoch)

            # 验证
            val_metrics = self.validate(epoch)

            # 学习率调度
            if self.scheduler:
                self.scheduler.step()

            epoch_time = time.time() - epoch_start

            # 日志
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.logger.info(
                f"Epoch [{epoch}/{num_epochs-1}] "
                f"Train Loss: {train_metrics['train_loss']:.4f} "
                f"Train Acc: {train_metrics['train_acc1']:.2f}% | "
                f"Val Loss: {val_metrics['val_loss']:.4f} "
                f"Val Acc: {val_metrics['val_acc1']:.2f}% | "
                f"LR: {current_lr:.6f} | "
                f"Time: {epoch_time:.1f}s"
            )

            # TensorBoard 记录
            self.writer.add_scalar("Loss/train", train_metrics["train_loss"], epoch)
            self.writer.add_scalar("Loss/val", val_metrics["val_loss"], epoch)
            self.writer.add_scalar("Acc/train_top1", train_metrics["train_acc1"], epoch)
            self.writer.add_scalar("Acc/val_top1", val_metrics["val_acc1"], epoch)
            self.writer.add_scalar("Acc/train_top5", train_metrics["train_acc5"], epoch)
            self.writer.add_scalar("Acc/val_top5", val_metrics["val_acc5"], epoch)
            self.writer.add_scalar("LR", current_lr, epoch)

            # 保存检查点
            is_best = val_metrics["val_acc1"] > self.best_acc
            if is_best:
                self.best_acc = val_metrics["val_acc1"]
                self.logger.info(f"  ★ 新最优模型! Val Acc: {self.best_acc:.2f}%")

            checkpoint_state = {
                "epoch": epoch + 1,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": (
                    self.scheduler.state_dict() if self.scheduler else None
                ),
                "best_acc": self.best_acc,
                "config": self.config,
            }

            # 保存最优模型
            if self.save_best and is_best:
                save_checkpoint(checkpoint_state, self.save_dir, is_best=True)

            # 周期性保存
            if (epoch + 1) % self.save_freq == 0:
                save_checkpoint(
                    checkpoint_state,
                    self.save_dir,
                    filename=f"checkpoint_epoch_{epoch+1}.pth",
                )

        # 保存最终模型
        save_checkpoint(checkpoint_state, self.save_dir, filename="last_model.pth")

        total_time = time.time() - total_start
        self.logger.info("=" * 60)
        self.logger.info(f"训练完成! 总耗时: {total_time/60:.1f} 分钟")
        self.logger.info(f"最优验证准确率: {self.best_acc:.2f}%")
        self.logger.info(f"模型已保存至: {self.save_dir}")
        self.logger.info("=" * 60)

        self.writer.close()

        return {"best_acc": self.best_acc}

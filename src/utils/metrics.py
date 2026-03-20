"""
评估指标工具
"""

from typing import Dict, Tuple

import torch
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


class AverageMeter:
    """滑动平均计算器，用于跟踪训练过程中的指标"""

    def __init__(self, name: str = "metric", fmt: str = ":.4f"):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = f"{{name}} {{val{self.fmt}}} (avg {{avg{self.fmt}}})"
        return fmtstr.format(**self.__dict__)


def accuracy(
    output: torch.Tensor, target: torch.Tensor, topk: Tuple[int, ...] = (1,)
) -> list:
    """
    计算 Top-K 准确率

    Args:
        output: 模型输出 (batch_size, num_classes)
        target: 真实标签 (batch_size,)
        topk: Top-K 元组

    Returns:
        各 Top-K 准确率列表
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size).item())
        return res


def compute_metrics(
    all_preds: np.ndarray,
    all_labels: np.ndarray,
    class_names: list = None,
) -> Dict:
    """
    计算详细评估指标

    Args:
        all_preds: 预测标签数组
        all_labels: 真实标签数组
        class_names: 类别名称列表

    Returns:
        包含各项指标的字典
    """
    # 总体准确率
    overall_acc = (all_preds == all_labels).sum() / len(all_labels)

    # Precision, Recall, F1
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )

    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)

    # 详细分类报告
    report = classification_report(
        all_labels, all_preds, target_names=class_names, zero_division=0
    )

    return {
        "accuracy": overall_acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm,
        "classification_report": report,
    }

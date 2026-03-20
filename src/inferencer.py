"""
推理器 - 封装模型推理流程
"""

import os
import json
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image

from src.models import build_model
from src.data.transforms import get_inference_transforms
from src.utils.metrics import accuracy, compute_metrics
from src.utils.logger import get_logger


# CIFAR-10 类别名称
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


class Inferencer:
    """PyTorch 推理器"""

    def __init__(self, config: Dict):
        self.config = config
        self.logger = get_logger()
        self.device = torch.device(
            config.get("inference", {}).get("device", "cuda")
            if torch.cuda.is_available()
            else "cpu"
        )
        self.use_amp = config.get("inference", {}).get("use_amp", False)

        # 加载模型
        self.model = self._load_model()
        self.model.eval()

        # 预处理
        dataset_name = config.get("eval", {}).get("dataset", "cifar10")
        self.transform = get_inference_transforms(dataset_name)

        self.logger.info(f"推理器初始化完成，设备: {self.device}")

    def _load_model(self) -> nn.Module:
        """加载模型和权重"""
        model_config = self.config.get("model", {})
        model = build_model(
            model_name=model_config.get("name", "resnet18"),
            num_classes=model_config.get("num_classes", 10),
        )

        checkpoint_path = model_config.get("checkpoint_path", "")
        if checkpoint_path and os.path.exists(checkpoint_path):
            checkpoint = torch.load(
                checkpoint_path, map_location=self.device, weights_only=False
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            self.logger.info(f"已加载模型权重: {checkpoint_path}")
            if "best_acc" in checkpoint:
                self.logger.info(f"  训练最优准确率: {checkpoint['best_acc']:.2f}%")
        else:
            self.logger.warning(f"未找到模型权重文件: {checkpoint_path}")

        model = model.to(self.device)
        return model

    @torch.no_grad()
    def predict_single(self, image_path: str) -> Dict:
        """
        单张图片推理

        Args:
            image_path: 图片路径

        Returns:
            推理结果字典
        """
        image = Image.open(image_path).convert("RGB")
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        if self.use_amp:
            with autocast():
                output = self.model(input_tensor)
        else:
            output = self.model(input_tensor)

        probabilities = torch.softmax(output, dim=1)
        top5_prob, top5_idx = probabilities.topk(5, dim=1)

        result = {
            "image_path": image_path,
            "predicted_class": CIFAR10_CLASSES[top5_idx[0][0].item()],
            "confidence": top5_prob[0][0].item(),
            "top5": [
                {
                    "class": CIFAR10_CLASSES[idx.item()],
                    "probability": prob.item(),
                }
                for prob, idx in zip(top5_prob[0], top5_idx[0])
            ],
        }

        return result

    @torch.no_grad()
    def predict_batch(self, image_paths: List[str]) -> List[Dict]:
        """批量图片推理"""
        results = []
        for path in tqdm(image_paths, desc="推理中"):
            result = self.predict_single(path)
            results.append(result)
        return results

    @torch.no_grad()
    def evaluate_dataset(self, test_loader: DataLoader) -> Dict:
        """
        在测试集上评估模型

        Args:
            test_loader: 测试数据 DataLoader

        Returns:
            评估结果字典
        """
        self.logger.info("开始测试集评估...")
        start_time = time.time()

        all_preds = []
        all_labels = []
        total_loss = 0.0
        criterion = nn.CrossEntropyLoss()

        top1_meter = AverageMeter("Acc@1")
        top5_meter = AverageMeter("Acc@5")

        pbar = tqdm(test_loader, desc="评估中", ncols=120)

        for inputs, targets in pbar:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            if self.use_amp:
                with autocast():
                    outputs = self.model(inputs)
                    loss = criterion(outputs, targets)
            else:
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)

            total_loss += loss.item() * inputs.size(0)

            acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
            top1_meter.update(acc1, inputs.size(0))
            top5_meter.update(acc5, inputs.size(0))

            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(targets.cpu().numpy())

        eval_time = time.time() - start_time
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        # 计算详细指标
        metrics = compute_metrics(all_preds, all_labels, class_names=CIFAR10_CLASSES)

        avg_loss = total_loss / len(test_loader.dataset)

        self.logger.info("=" * 60)
        self.logger.info("测试集评估结果:")
        self.logger.info(f"  Loss:     {avg_loss:.4f}")
        self.logger.info(f"  Top-1 Acc: {top1_meter.avg:.2f}%")
        self.logger.info(f"  Top-5 Acc: {top5_meter.avg:.2f}%")
        self.logger.info(f"  Precision: {metrics['precision']:.4f}")
        self.logger.info(f"  Recall:    {metrics['recall']:.4f}")
        self.logger.info(f"  F1 Score:  {metrics['f1_score']:.4f}")
        self.logger.info(f"  评估耗时:  {eval_time:.2f}s")
        self.logger.info("-" * 60)
        self.logger.info("分类报告:")
        self.logger.info(f"\n{metrics['classification_report']}")
        self.logger.info("=" * 60)

        return {
            "loss": avg_loss,
            "top1_acc": top1_meter.avg,
            "top5_acc": top5_meter.avg,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "eval_time": eval_time,
        }

    def save_results(self, results: List[Dict], output_path: str):
        """保存推理结果到 JSON"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        self.logger.info(f"推理结果已保存至: {output_path}")


# 需要导入 AverageMeter
from src.utils.metrics import AverageMeter

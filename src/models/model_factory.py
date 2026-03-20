"""
模型工厂 - 根据配置构建模型
"""

import torch.nn as nn

from .resnet import ResNet18, ResNet34
from .simple_cnn import SimpleCNN


_MODEL_REGISTRY = {
    "resnet18": ResNet18,
    "resnet34": ResNet34,
    "simple_cnn": SimpleCNN,
}


def build_model(model_name: str, num_classes: int = 10, **kwargs) -> nn.Module:
    """
    根据模型名称构建模型

    Args:
        model_name: 模型名称
        num_classes: 分类数
        **kwargs: 额外参数

    Returns:
        nn.Module: 模型实例
    """
    model_name = model_name.lower()

    if model_name not in _MODEL_REGISTRY:
        available = ", ".join(_MODEL_REGISTRY.keys())
        raise ValueError(
            f"未知模型: '{model_name}'。可用模型: {available}"
        )

    model = _MODEL_REGISTRY[model_name](num_classes=num_classes, **kwargs)
    return model


def list_models():
    """列出所有可用模型"""
    return list(_MODEL_REGISTRY.keys())

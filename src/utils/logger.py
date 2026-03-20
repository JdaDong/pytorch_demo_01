"""
日志工具模块
"""

import os
import sys
import logging
from datetime import datetime
from typing import Optional


_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_logger_initialized = False


def setup_logger(
    name: str = "pytorch_demo",
    log_dir: Optional[str] = None,
    level: int = logging.INFO,
    log_to_file: bool = True,
) -> logging.Logger:
    """
    配置并返回 Logger

    Args:
        name: Logger 名称
        log_dir: 日志文件存放目录
        level: 日志级别
        log_to_file: 是否同时写入文件

    Returns:
        logging.Logger
    """
    global _logger_initialized

    logger = logging.getLogger(name)
    logger.setLevel(level)

    if _logger_initialized:
        return logger

    # 控制台 Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    logger.addHandler(console_handler)

    # 文件 Handler
    if log_to_file and log_dir:
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(file_handler)

    _logger_initialized = True
    return logger


def get_logger(name: str = "pytorch_demo") -> logging.Logger:
    """获取已有的 Logger"""
    return logging.getLogger(name)

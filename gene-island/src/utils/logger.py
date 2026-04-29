# src/utils/logger.py

import logging
import sys


def setup_logger(log_file, file_mode='w', level=logging.INFO):
    """
    创建一个文件日志记录器，同时可选输出到终端。
    
    Args:
        log_file: 日志文件路径
        file_mode: 文件写入模式，'w' 覆盖，'a' 追加
        level: 日志级别，默认 INFO
    
    Returns:
        logging.Logger 实例
    """
    logger = logging.getLogger('GIPredictor')
    logger.setLevel(level)
    logger.handlers.clear()  # 避免重复添加 handler

    # 文件 handler
    fh = logging.FileHandler(log_file, mode=file_mode)
    fh.setLevel(level)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # 可选：同时输出到控制台（如需关闭，注释下面两行）
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger
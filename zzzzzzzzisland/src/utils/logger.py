# src/utils/logger.py
import logging
import sys
import os

def setup_logger(log_file="train.log", file_mode="a"):
    """配置全局日志记录器"""
    # 确保日志文件所在的目录存在
    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)

    logger = logging.getLogger("GIPredictor")
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    if not any(getattr(h, "_gi_console_handler", False) for h in logger.handlers):
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        console_handler._gi_console_handler = True
        logger.addHandler(console_handler)

    abs_log_file = os.path.abspath(log_file)
    existing_file_handler = next(
        (h for h in logger.handlers if getattr(h, "_gi_log_file", None) == abs_log_file),
        None,
    )
    if existing_file_handler is not None:
        current_mode = getattr(existing_file_handler, "_gi_log_mode", "a")
        if current_mode != file_mode:
            logger.removeHandler(existing_file_handler)
            existing_file_handler.close()
            existing_file_handler = None

    if existing_file_handler is None:
        file_handler = logging.FileHandler(abs_log_file, mode=file_mode, encoding='utf-8')
        file_handler.setFormatter(formatter)
        file_handler._gi_log_file = abs_log_file
        file_handler._gi_log_mode = file_mode
        logger.addHandler(file_handler)

    return logger

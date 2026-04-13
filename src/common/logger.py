# logger.py
# Purpose: Centralized logging configuration for the pipeline.

import logging
import sys


def get_logger(name=__name__, level=logging.INFO):
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger

def setup_logger(name=__name__, level=logging.INFO):
    """Setup and return a logger instance."""
    return get_logger(name, level)

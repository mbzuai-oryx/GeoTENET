"""Loggers that write to the console (the launch scripts keep the console output in the run folder)."""
import logging

FORMAT = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")


def get_logger(name, level=logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(FORMAT)
        logger.addHandler(handler)
        logger.propagate = False
    return logger

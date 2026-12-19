from __future__ import annotations
import logging, sys
from pathlib import Path

def setup_logger(name: str, log_path: Path, level: int = logging.INFO, *,
                 console: bool = True) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    # avoid dup handlers if called twice in a notebook
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt)

    logger.addHandler(fh)
    if console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    logger.propagate = False
    return logger


class CtxAdapter(logging.LoggerAdapter):
    """Add per-record context like dataset/id/clip without repeating it in each log call."""
    def process(self, msg, kwargs):
        ctx = " ".join(f"{k}={v}" for k, v in self.extra.items() if v is not None)
        return (f"[{ctx}] {msg}", kwargs)

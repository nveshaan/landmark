"""Console + file logging and a simple progress/ETA tracker."""
from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path


def setup_logging(results_dir: str, name: str = "run") -> logging.Logger:
    log_dir = Path(results_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = logging.getLogger("lmbench")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)
    fileh = logging.FileHandler(log_dir / f"{name}_{stamp}.log")
    fileh.setFormatter(fmt)
    logger.addHandler(fileh)
    logger.info("log file: %s", fileh.baseFilename)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("lmbench")


class Progress:
    """Counts finished jobs and estimates remaining time."""

    def __init__(self, total: int, already_done: int):
        self.total = total
        self.done = already_done
        self.start_done = already_done
        self.t0 = time.time()

    def tick(self, n: int = 1) -> str:
        self.done += n
        new = self.done - self.start_done
        elapsed = time.time() - self.t0
        rate = elapsed / max(new, 1)
        remaining = rate * max(self.total - self.done, 0)
        return (f"[{self.done}/{self.total} | {100 * self.done / max(self.total, 1):5.1f}% "
                f"| ETA {_fmt(remaining)}]")


def _fmt(sec: float) -> str:
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m" if h else f"{m:d}m{s:02d}s"

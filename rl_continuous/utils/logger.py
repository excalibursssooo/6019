from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from torch.utils.tensorboard import SummaryWriter


class ExperimentLogger:
    """Thin logger wrapping TensorBoard and jsonl metrics."""

    def __init__(self, log_dir: str) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        self.metrics_file = self.log_dir / "metrics.jsonl"

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        self.writer.add_scalar(tag, value, step)

    def log_metrics(self, metrics: dict[str, Any], step: int) -> None:
        record = {"step": step, **metrics}
        self.writer.add_scalars("train", metrics, step)
        with self.metrics_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def close(self) -> None:
        self.writer.close()

from abc import ABC, abstractmethod
from pathlib import Path
import yaml
from .config import Config
from .detector import Detection


class BaseUseCase(ABC):
    def __init__(self, cfg: Config):
        self.cfg = cfg

    @abstractmethod
    def prepare_data(self) -> None:
        """Create or download images + YOLO labels into cfg.dataset_dir."""

    def postprocess(self, image, detections: list[Detection]):
        """Turn raw boxes into use-case meaning. Default: return as-is."""
        return detections

    def dataset_yaml(self) -> Path:
        """Writes the YOLO dataset file and returns its path."""
        path = self.cfg.dataset_dir / "dataset.yaml"
        data = {
            "path": str(self.cfg.dataset_dir),
            "train": "images/train",
            "val": "images/val",
            "names": {i: n for i, n in enumerate(self.cfg.classes)},
        }
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f)
        return path
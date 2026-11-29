from dataclasses import dataclass
from pathlib import Path
from ultralytics import YOLO
from .config import Config


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


class Detector:
    def __init__(self, cfg: Config, weights: str | Path | None = None):
        self.cfg = cfg
        self.model = YOLO(str(weights or cfg.model))

    def train(self, dataset_yaml: Path):
        return self.model.train(
            data=str(dataset_yaml),
            imgsz=self.cfg.imgsz,
            epochs=self.cfg.epochs,
            batch=self.cfg.batch,
            device=self.cfg.device,
            project=str(self.cfg.run_dir),
            name="train",
            exist_ok=True,
        )

    def evaluate(self, dataset_yaml: Path):
        return self.model.val(data=str(dataset_yaml), device=self.cfg.device)

    def predict(self, source) -> list[list[Detection]]:
        """Returns one list of detections per input image."""
        results = self.model.predict(
            source=source, conf=self.cfg.conf,
            imgsz=self.cfg.imgsz, device=self.cfg.device, verbose=False,
        )
        all_dets = []
        for r in results:
            dets = []
            for box in r.boxes:
                cls = int(box.cls)
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                dets.append(Detection(cls, r.names[cls], float(box.conf), x1, y1, x2, y2))
            all_dets.append(dets)
        return all_dets
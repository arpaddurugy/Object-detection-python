from pathlib import Path
import cv2
import numpy as np
from .detector import Detection


def _color(class_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(class_id)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def draw(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    out = image.copy()
    for d in detections:
        c = _color(d.class_id)
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(out, p1, p2, c, 1)
        cv2.putText(out, f"{d.class_name} {d.confidence:.2f}",
                    (p1[0], max(p1[1] - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1)
    return out


def save(image: np.ndarray, path: str | Path) -> None:
    cv2.imwrite(str(path), image)
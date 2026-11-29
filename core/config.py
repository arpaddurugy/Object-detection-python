from dataclasses import dataclass, field
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    usecase: str
    classes: list[str]
    model: str = "yolov8n.pt"      # pretrained starting weights
    imgsz: int = 640
    epochs: int = 50
    batch: int = 16
    device: str = "cpu"
    conf: float = 0.25             # min confidence for predictions
    data_dir: Path = PROJECT_ROOT / "data"
    models_dir: Path = PROJECT_ROOT / "models"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    extra: dict = field(default_factory=dict)  # use-case-specific settings

    @property
    def dataset_dir(self) -> Path:
        return self.data_dir / self.usecase

    @property
    def run_dir(self) -> Path:
        return self.models_dir / self.usecase


def load_config(path: str | Path) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    known = set(Config.__dataclass_fields__) - {"extra"}
    main = {k: v for k, v in raw.items() if k in known}
    extra = {k: v for k, v in raw.items() if k not in known}

    for key in ("data_dir", "models_dir", "outputs_dir"):
        if key in main:
            p = Path(main[key])
            main[key] = p if p.is_absolute() else PROJECT_ROOT / p

    cfg = Config(**main, extra=extra)
    for d in (cfg.dataset_dir, cfg.run_dir, cfg.outputs_dir):
        d.mkdir(parents=True, exist_ok=True)
    return cfg
import argparse
import importlib
from pathlib import Path

import cv2

from core import Detector, load_config
from core.config import PROJECT_ROOT
from core.visualize import draw, save


def load_usecase(name: str, cfg):
    module = importlib.import_module(f"usecases.{name}.usecase")
    return module.UseCase(cfg)


def default_weights(cfg) -> Path | None:
    best = cfg.run_dir / "train" / "weights" / "best.pt"
    return best if best.exists() else None


def main():
    parser = argparse.ArgumentParser(description="Modular object detection")
    parser.add_argument("--usecase", required=True, help="folder name under usecases/")
    parser.add_argument("--mode", required=True,
                        choices=["prepare", "train", "eval", "predict", "webcam"])
    parser.add_argument("--config", help="path to YAML (default: configs/<usecase>.yaml)")
    parser.add_argument("--weights", help="model weights (default: latest best.pt)")
    parser.add_argument("--source", help="image or folder for predict mode")
    parser.add_argument("--camera", type=int, default=0, help="camera index for webcam mode")
    args = parser.parse_args()
    
    config_path = args.config or PROJECT_ROOT / "configs" / f"{args.usecase}.yaml"
    cfg = load_config(config_path)
    usecase = load_usecase(args.usecase, cfg)

    if args.mode == "prepare":
        usecase.prepare_data()
        print(f"Data ready in {cfg.dataset_dir}")

    elif args.mode == "train":
        detector = Detector(cfg)  # starts from pretrained weights in config
        detector.train(usecase.dataset_yaml())
        print(f"Training done. Weights in {cfg.run_dir / 'train' / 'weights'}")

    elif args.mode == "eval":
        weights = args.weights or default_weights(cfg) or cfg.model
        detector = Detector(cfg, weights)
        detector.evaluate(usecase.dataset_yaml())

    elif args.mode == "predict":
        if not args.source:
            raise SystemExit("predict mode needs --source")
        weights = args.weights or default_weights(cfg) or cfg.model
        detector = Detector(cfg, weights)

        src = Path(args.source)
        images = sorted(src.glob("*.[pj]*g")) if src.is_dir() else [src]
        if not images:
            raise SystemExit(f"No .jpg or .png images found in {src}")
        for img_path in images:
            image = cv2.imread(str(img_path))
            dets = detector.predict(image)[0]
            result = usecase.postprocess(image, dets)
            save(draw(image, dets), cfg.outputs_dir / f"pred_{img_path.name}")
            print(f"{img_path.name}: {len(dets)} detections")
            if result is not dets:
                print(result)
    elif args.mode == "webcam":
        weights = args.weights or default_weights(cfg) or cfg.model
        detector = Detector(cfg, weights)

        cap =cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            raise SystemExit(f"Could not open camera {args.camera}")

        print("Webcam running - press Q in the video window to quit")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = detector.predict(frame)[0]
            cv2.imshow("Object Detection", draw(frame, dets))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
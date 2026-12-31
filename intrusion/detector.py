"""YOLO26 wrapper: one call per frame, returns only persons, dogs, cows and elephants."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .config import ModelCfg

log = logging.getLogger("intrusion")

PERSON = 0
ANIMALS = (16, 19, 20)  # COCO: dog, cow, elephant
CLASSES = (PERSON, *ANIMALS)
CLASS_NAMES = {0: "person", 16: "dog", 19: "cow", 20: "elephant"}


class DetectorError(RuntimeError):
    pass


class Detector:
    def __init__(self, cfg: ModelCfg, base_dir: Path, min_confidence: float):
        import torch
        from ultralytics import YOLO

        self.cfg, self.conf = cfg, min_confidence
        self.device = ("cuda:0" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device
        if self.device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise DetectorError(f"model.device is '{cfg.device}' but PyTorch cannot see a CUDA GPU. "
                                    "Install the CUDA build of torch, or set model.device to 'cpu'.")
            self.device = "cuda:0" if self.device == "cuda" else self.device
            if int(self.device.split(":")[1]) >= torch.cuda.device_count():
                raise DetectorError(f"model.device is '{cfg.device}' but only "
                                    f"{torch.cuda.device_count()} GPU(s) found")
        weights = Path(cfg.weights).expanduser()
        if not weights.is_absolute():
            weights = base_dir / weights
        try:
            self.model = YOLO(str(weights))  # downloads official weights if the file is missing
        except Exception as exc:
            raise DetectorError(f"cannot load model {weights}: {exc}") from None
        wrong = {i: self.model.names.get(i) for i, n in CLASS_NAMES.items() if self.model.names.get(i) != n}
        if wrong:
            raise DetectorError(f"{weights.name} does not use the COCO class ids (got {wrong})")
        self.fp16 = cfg.fp16 and self.device != "cpu"
        self.detect(np.zeros((720, 1280, 3), np.uint8))  # warm up, so the first real frame is not slow
        log.info("model %s on %s (%s, imgsz %d, conf >= %.2f)", weights.name, self.device,
                 "fp16" if self.fp16 else "fp32", cfg.imgsz, min_confidence)

    def detect(self, image: np.ndarray) -> np.ndarray:
        """BGR frame -> (N, 6) float array of x1, y1, x2, y2, confidence, class_id in frame pixels."""
        result = self.model.predict(image, imgsz=self.cfg.imgsz, conf=self.conf, iou=self.cfg.iou,
                                    classes=list(CLASSES), device=self.device, max_det=1000,
                                    quantize=16 if self.fp16 else None, verbose=False)[0]
        return result.boxes.data.cpu().numpy().astype(np.float32).reshape(-1, 6)

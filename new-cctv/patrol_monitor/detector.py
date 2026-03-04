"""
detector.py – YOLOv8 person detector wrapper.

Returns a list of bounding boxes [x1, y1, x2, y2] (absolute pixel coords)
and their confidence scores for every person visible in a frame.
"""

from __future__ import annotations
from typing import List, Tuple
import numpy as np

from config import YOLO_MODEL, DETECTION_CONFIDENCE, DETECTION_CLASSES


class PersonDetector:
    """Thin wrapper around an Ultralytics YOLOv8 model."""

    def __init__(self, model_path: str = YOLO_MODEL) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is not installed. Run:  pip install ultralytics"
            ) from exc

        self.model = YOLO(model_path)
        self.conf = DETECTION_CONFIDENCE
        self.classes = DETECTION_CLASSES
        print(f"[Detector] Loaded model: {model_path}")

    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Run inference on *frame* (BGR numpy array).

        Returns
        -------
        list of (x1, y1, x2, y2, confidence)  – all in absolute pixel coords.
        """
        results = self.model.predict(
            frame,
            conf=self.conf,
            classes=self.classes,
            verbose=False,
            device="cpu",        # change to 0 for GPU
        )

        detections: List[Tuple[int, int, int, int, float]] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                detections.append((int(x1), int(y1), int(x2), int(y2), conf))

        return detections

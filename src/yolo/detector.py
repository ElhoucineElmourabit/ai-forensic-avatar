from ultralytics import YOLO
from typing import List, Dict
from collections import Counter
from datetime import datetime
import os


class YOLODetector:
    def __init__(
        self,
        base_model_path: str = "yolo11n.pt",
        forensic_model_path: str = None
    ):
        self.base_model = YOLO(base_model_path)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        if forensic_model_path is None:
            forensic_model_path = os.path.join(current_dir, "fine_tuned_yolo.pt")

        self.forensic_model = YOLO(forensic_model_path)

    def _run_model(self, model: YOLO, image_path: str) -> Dict:
        #ignore anything it's not 80% sure about
        results = model(image_path, verbose=False, conf=0.5)

        detected_names = []
        for result in results:
            class_indices = result.boxes.cls.tolist()
            detected_names.extend(
                [result.names[int(idx)] for idx in class_indices]
            )

        return dict(Counter(detected_names))

    def detect(self, image_path: str) -> List[Dict]:
        """
        Runs both YOLO models and returns evidence entries.
        """
        base_detections = self._run_model(self.base_model, image_path)
        forensic_detections = self._run_model(self.forensic_model, image_path)

        evidence = []

        if base_detections:
            evidence.append({
                "content": f"Base YOLO detections: {base_detections}"
            })

        if forensic_detections:
            evidence.append({
                "content": f"Forensic YOLO detections: {forensic_detections}"
            })

        return evidence


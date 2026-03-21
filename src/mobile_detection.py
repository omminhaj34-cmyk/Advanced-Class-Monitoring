import os
from ultralytics import YOLO

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "yolov8n.pt")

class MobileDetector:
    def __init__(self):
        # Load YOLOv8 nano model (fast enough for CPU)
        self.model = YOLO(MODEL_PATH)

    def detect(self, frame):
        """
        Detect mobile phones in a frame.
        Returns True if a phone is detected, else False.
        """
        results = self.model(
            frame,
            conf=0.4,
            classes=[67],  # 67 = cell phone in COCO dataset
            verbose=False
        )

        if len(results) == 0:
            return False

        return len(results[0].boxes) > 0
import os
from ultralytics import YOLO

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "yolov8n.pt")

class WritingDetector:
    def __init__(self):
        # Load YOLOv8 nano model (fast enough for CPU)
        self.model = YOLO(MODEL_PATH)

    def detect(self, frame):
        """
        Detect books in a frame. book class is 73 in COCO.
        Returns True if a book is detected, else False.
        """
        results = self.model(
            frame,
            conf=0.4,
            classes=[73],  # 73 = book in COCO dataset
            verbose=False
        )

        if len(results) == 0:
            return False

        return len(results[0].boxes) > 0

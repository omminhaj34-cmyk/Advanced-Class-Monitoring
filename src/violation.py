import cv2
import time
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIOLATIONS_DIR = os.path.join(PROJECT_ROOT, "violations")

class ViolationLogger:
    def __init__(self):
        self.last_time = {}
        self.cooldown = 20  # seconds between alerts
        os.makedirs(VIOLATIONS_DIR, exist_ok=True)

    def allowed(self, violation_type):
        now = time.time()

        if violation_type not in self.last_time:
            self.last_time[violation_type] = 0

        if now - self.last_time[violation_type] > self.cooldown:
            self.last_time[violation_type] = now
            return True

        return False

    def save(self, frame, bbox, violation_type):
        filename = f"{violation_type}_{int(time.time())}.jpg"
        filepath = os.path.join(VIOLATIONS_DIR, filename)
        cv2.imwrite(filepath, frame)

        return filepath
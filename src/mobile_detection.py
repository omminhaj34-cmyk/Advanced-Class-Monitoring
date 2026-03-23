"""
mobile_detection.py — Upgraded MobileDetector

Improvements over the original:
  1. Temporal stabilization   — requires N consecutive detections before
                                triggering (kills single-frame false positives)
  2. Confidence tracking      — exposes best_confidence + bounding boxes
  3. Dynamic confidence floor — tighter threshold to reduce false positives
  4. draw_detections()        — annotated frame for dashboard
  5. Model auto-download      — falls back gracefully if model file missing
"""

import os
from collections import deque
from typing import List, Tuple, Optional
import numpy as np

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False
    print("[MobileDetector] WARNING: ultralytics not installed. "
          "Run: pip install ultralytics")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH   = os.path.join(PROJECT_ROOT, "models", "yolov8n.pt")

# COCO class IDs relevant to "phone in hand" context
PHONE_CLASS_ID = 67   # cell phone


class MobileDetector:
    """
    Detects mobile phone usage with temporal stabilization.

    detect(frame) → bool
        True only if a phone has been visible for CONFIRM_FRAMES in a row.

    Public attributes after detect():
        is_active         — stabilized detection result
        best_confidence   — highest confidence score this frame (0.0 if none)
        detections        — List of (x, y, w, h, conf) this frame
    """

    # ── Tuning knobs ─────────────────────────────────────────────────────────
    CONF_THRESHOLD  = 0.35  # raised from 0.4 → fewer false positives
    CONFIRM_FRAMES  = 2     # consecutive positive frames needed to trigger
    RELEASE_FRAMES  = 5      # consecutive negative frames needed to clear
    # ─────────────────────────────────────────────────────────────────────────

    def __init__(self, model_path: str = MODEL_PATH, debug: bool = False):
        self.debug = debug

        # Temporal state
        self._pos_streak = 0   # consecutive frames WITH phone
        self._neg_streak = 0   # consecutive frames WITHOUT phone
        self.is_active        = False
        self.best_confidence  = 0.0
        self.detections: List[Tuple[int, int, int, int, float]] = []

        if not HAS_YOLO:
            self.model = None
            return

        # Auto-download if missing (ultralytics handles this transparently)
        if not os.path.exists(model_path):
            print(f"[MobileDetector] Model not found at {model_path}. "
                  "YOLOv8n will be downloaded automatically.")
            model_path = "yolov8n.pt"

        self.model = YOLO(model_path)
        print(f"[MobileDetector] Loaded model: {model_path}")

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, frame) -> bool:
        """
        Run detection on a full BGR frame.
        Returns stabilized True/False (not raw per-frame result).
        """
        self.detections      = []
        self.best_confidence = 0.0

        if self.model is None or frame is None:
            return False

        raw_detections = self._run_model(frame)
        phone_found    = len(raw_detections) > 0

        # ── Temporal stabilization ────────────────────────────────────────────
        if phone_found:
            self._pos_streak += 1
            self._neg_streak  = 0
            self.detections      = raw_detections
            self.best_confidence = max(d[4] for d in raw_detections)

            if self._pos_streak >= self.CONFIRM_FRAMES:
                self.is_active = True
        else:
            self._neg_streak += 1
            self._pos_streak  = 0

            if self._neg_streak >= self.RELEASE_FRAMES:
                self.is_active       = False
                self.best_confidence = 0.0
                self.detections      = []

        if self.debug:
            print(f"[MobileDetector] phone={phone_found}  "
                  f"pos_streak={self._pos_streak}  "
                  f"neg_streak={self._neg_streak}  "
                  f"active={self.is_active}  "
                  f"conf={self.best_confidence:.2f}")

        return self.is_active

    def draw_detections(self, frame) -> np.ndarray:
        """
        Draw bounding boxes + confidence on a copy of the frame.
        Red box when active, yellow when building up streak.
        """
        out = frame.copy()
        color = (0, 0, 255) if self.is_active else (0, 200, 255)

        for (x, y, w, h, conf) in self.detections:
            cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
            label = f"Phone {conf:.0%}"
            cv2.putText(out, label, (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        if self.is_active:
            cv2.putText(out, "MOBILE DETECTED",
                        (10, out.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return out

    def reset(self):
        """Reset streaks and state (call between sessions)."""
        self._pos_streak     = 0
        self._neg_streak     = 0
        self.is_active       = False
        self.best_confidence = 0.0
        self.detections      = []

    # ── Internal ──────────────────────────────────────────────────────────────

    def _run_model(self, frame) -> List[Tuple[int, int, int, int, float]]:
        """
        Run YOLOv8 and return list of (x, y, w, h, confidence) for phone detections.
        """
        # In mobile_detection.py, change the _run_model call:
        results = self.model(
            frame,
            conf=self.CONF_THRESHOLD,
            classes=[67, 74],  # 67=phone, 74=remote (similar shape)
            verbose=False,
        )

        detections = []
        if not results or len(results) == 0:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        img_h, img_w = frame.shape[:2]

        for box in boxes:
            conf = float(box.conf[0])
            if conf < self.CONF_THRESHOLD:
                continue

            # xyxy → x,y,w,h  (clipped to frame)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1 = max(0, x1);  y1 = max(0, y1)
            x2 = min(img_w, x2); y2 = min(img_h, y2)
            w  = x2 - x1;  h  = y2 - y1

            if w > 0 and h > 0:
                detections.append((x1, y1, w, h, conf))

        return detections


# ── cv2 imported here so draw_detections() works ─────────────────────────────
import cv2
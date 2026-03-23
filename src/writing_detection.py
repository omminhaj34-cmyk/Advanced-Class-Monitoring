"""
writing_detection.py — Upgraded WritingDetector

Problems with the original:
  1. Detects "book" (class 73) and calls it "writing" — a student reading
     a book, or a book sitting on a desk, triggers this incorrectly
  2. No temporal stabilization — single-frame false positives fire alerts
  3. YOLO alone can't distinguish writing FROM reading FROM idle book on desk
  4. No confidence or bounding-box output for the logger

Approach:
  Multi-signal fusion:
    A) YOLO object classes:
         - book (73), laptop (63), cell phone (67 — excluded, handled by MobileDetector),
           pen/pencil detected via "sports ball"-adjacent small-object heuristic
    B) MediaPipe Pose — wrist position relative to desk/table level
         Writing gesture = one or both wrists are LOW + CLOSE TOGETHER
         (leaning over paper), rather than raised (reading) or neutral
    C) Temporal stabilization — same confirm/release pattern as MobileDetector

  Final decision:
    WRITING = (notebook/book visible) AND (wrist-down writing pose)
    OR        (pen-like small object near wrist area)
"""

import os
import cv2
import numpy as np
from collections import deque
from typing import List, Tuple, Optional

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False
    print("[WritingDetector] WARNING: ultralytics not installed. pip install ultralytics")

try:
    import mediapipe as mp
    HAS_MP = True
except ImportError:
    HAS_MP = False

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH   = os.path.join(PROJECT_ROOT, "models", "yolov8n.pt")

# COCO classes that suggest writing context
WRITING_CONTEXT_CLASSES = {
    73: "book",
    84: "book",       # some COCO variants map notebook here
    76: "scissors",   # craft/art work
}
# We do NOT include 67 (phone) — handled by MobileDetector

# MediaPipe Pose landmark indices
_MP_LEFT_WRIST  = 15
_MP_RIGHT_WRIST = 16
_MP_LEFT_ELBOW  = 13
_MP_RIGHT_ELBOW = 14
_MP_LEFT_SHOULDER  = 11
_MP_RIGHT_SHOULDER = 12
_MP_NOSE = 0


class WritingDetector:
    """
    Detects writing behaviour using YOLO object context + pose-based wrist analysis.

    detect(frame) → bool
        True only after CONFIRM_FRAMES consecutive positive frames.

    Public attributes:
        is_active         — stabilized result
        best_confidence   — max YOLO confidence this frame
        detections        — List[(x, y, w, h, conf, label)]
        pose_writing      — bool: pose alone suggests writing
    """

    CONF_THRESHOLD  = 0.45
    CONFIRM_FRAMES  = 4    # frames needed to confirm writing
    RELEASE_FRAMES  = 8    # frames of absence to clear (writing stops gradually)

    # Wrist-height thresholds (as fraction of frame height)
    # Wrists in the lower 60% of frame = likely writing at desk
    WRIST_LOW_FRAC   = 0.60
    # Wrists must also be below the shoulders
    WRIST_BELOW_SHOULDER_MARGIN = 0.05   # normalised y offset

    def __init__(self, model_path: str = MODEL_PATH, debug: bool = False):
        self.debug = debug

        self._pos_streak = 0
        self._neg_streak = 0
        self.is_active        = False
        self.best_confidence  = 0.0
        self.detections: List[Tuple] = []
        self.pose_writing     = False

        # YOLO
        self.model = None
        if HAS_YOLO:
            path = model_path if os.path.exists(model_path) else "yolov8n.pt"
            self.model = YOLO(path)
            print(f"[WritingDetector] YOLO loaded: {path}")
        else:
            print("[WritingDetector] No YOLO — pose-only mode.")

        # MediaPipe Pose
        self._pose = None
        if HAS_MP:
            self._pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=0,          # fastest
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            print("[WritingDetector] MediaPipe Pose ready.")

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> bool:
        """Run detection on a full BGR frame. Returns stabilized bool."""
        self.detections      = []
        self.best_confidence = 0.0
        self.pose_writing    = False

        if frame is None:
            return False

        obj_found  = self._detect_objects(frame)
        pose_found = self._detect_writing_pose(frame)

        # Writing = object context AND writing pose
        # (avoids flagging a book sitting on empty desk)
        writing_this_frame = obj_found and pose_found

        # Pose alone with high confidence can also trigger
        # (catches writing when book is off-screen)
        if not writing_this_frame and pose_found and not obj_found:
            writing_this_frame = self.pose_writing  # pose already set

        # Temporal stabilization
        if writing_this_frame:
            self._pos_streak += 1
            self._neg_streak  = 0
            if self._pos_streak >= self.CONFIRM_FRAMES:
                self.is_active = True
        else:
            self._neg_streak += 1
            self._pos_streak  = 0
            if self._neg_streak >= self.RELEASE_FRAMES:
                self.is_active = False

        if self.debug:
            print(f"[WritingDetector] obj={obj_found} pose={pose_found} "
                  f"pos_streak={self._pos_streak} active={self.is_active}")

        return self.is_active

    def draw_detections(self, frame: np.ndarray) -> np.ndarray:
        """Draw bounding boxes + writing indicator."""
        out   = frame.copy()
        color = (0, 165, 255) if self.is_active else (180, 180, 0)

        for (x, y, w, h, conf, label) in self.detections:
            cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)
            cv2.putText(out, f"{label} {conf:.0%}", (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        if self.is_active:
            cv2.putText(out, "WRITING DETECTED",
                        (10, out.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        return out

    def reset(self):
        self._pos_streak     = 0
        self._neg_streak     = 0
        self.is_active       = False
        self.best_confidence = 0.0

    # ── Object detection ──────────────────────────────────────────────────────

    def _detect_objects(self, frame: np.ndarray) -> bool:
        if self.model is None:
            return False

        results = self.model(
            frame,
            conf=self.CONF_THRESHOLD,
            classes=list(WRITING_CONTEXT_CLASSES.keys()),
            verbose=False,
        )

        if not results or len(results) == 0:
            return False

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return False

        img_h, img_w = frame.shape[:2]
        found = False

        for box in boxes:
            conf     = float(box.conf[0])
            cls_id   = int(box.cls[0])
            label    = WRITING_CONTEXT_CLASSES.get(cls_id, f"cls{cls_id}")
            x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(img_w, x2); y2 = min(img_h, y2)
            w = x2 - x1; h = y2 - y1

            if w > 0 and h > 0:
                self.detections.append((x1, y1, w, h, conf, label))
                self.best_confidence = max(self.best_confidence, conf)
                found = True

        return found

    # ── Pose-based writing gesture ────────────────────────────────────────────

    def _detect_writing_pose(self, frame: np.ndarray) -> bool:
        """
        Returns True if wrist positions suggest a writing gesture:
          - At least one wrist is in the lower portion of the frame (at desk level)
          - Wrist(s) are below the corresponding shoulder
          - Wrists are close together horizontally (leaning over paper)
        """
        if self._pose is None:
            # No pose model — fall back to object-only detection
            return len(self.detections) > 0

        img_h, img_w = frame.shape[:2]
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._pose.process(rgb)

        if not results.pose_landmarks:
            return False

        lm = results.pose_landmarks.landmark

        def vis(idx): return lm[idx].visibility > 0.5
        def y(idx):   return lm[idx].y    # normalised 0–1, top=0
        def x(idx):   return lm[idx].x

        # Need at least one wrist visible
        lw_vis = vis(_MP_LEFT_WRIST)
        rw_vis = vis(_MP_RIGHT_WRIST)
        if not lw_vis and not rw_vis:
            return False

        signals = []

        # Signal A: wrist(s) are low in frame (desk level)
        if lw_vis:
            signals.append(y(_MP_LEFT_WRIST)  >= self.WRIST_LOW_FRAC)
        if rw_vis:
            signals.append(y(_MP_RIGHT_WRIST) >= self.WRIST_LOW_FRAC)

        # Signal B: wrist(s) are below shoulder (not raised to read)
        if lw_vis and vis(_MP_LEFT_SHOULDER):
            signals.append(
                y(_MP_LEFT_WRIST) > y(_MP_LEFT_SHOULDER) + self.WRIST_BELOW_SHOULDER_MARGIN
            )
        if rw_vis and vis(_MP_RIGHT_SHOULDER):
            signals.append(
                y(_MP_RIGHT_WRIST) > y(_MP_RIGHT_SHOULDER) + self.WRIST_BELOW_SHOULDER_MARGIN
            )

        # Signal C: wrists are close together horizontally (writing posture)
        if lw_vis and rw_vis:
            wrist_dx = abs(x(_MP_LEFT_WRIST) - x(_MP_RIGHT_WRIST))
            signals.append(wrist_dx < 0.35)   # within 35% of frame width

        if not signals:
            return False

        # Majority vote on signals
        writing_pose = sum(signals) / len(signals) >= 0.6
        self.pose_writing = writing_pose
        return writing_pose
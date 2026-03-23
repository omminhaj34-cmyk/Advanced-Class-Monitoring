"""
face_tracker.py — Upgraded FaceTracker
Improvements over the original:
  1. model_selection=1  → better for classroom distances (> 2 m)
  2. Per-face confidence score exposed
  3. IoU-based face ID tracking  → stable IDs across frames (no flicker)
  4. Temporal smoothing          → bounding boxes don't jump around
  5. Padding option              → expose more of the face to AttentionDetector
  6. draw_faces() helper         → annotated frame for dashboard
  7. Same simple fallback for no-mediapipe environments
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

try:
    import mediapipe as mp
    HAS_MP = True
    mp_face_detection = mp.solutions.face_detection
except (ImportError, AttributeError):
    HAS_MP = False


# ─────────────────────────────────────────────
#  Data structure for one tracked face
# ─────────────────────────────────────────────
@dataclass
class TrackedFace:
    face_id:    int
    x:          int
    y:          int
    w:          int
    h:          int
    confidence: float = 1.0
    missed_frames: int = 0          # frames since last detection
    _smooth_box: np.ndarray = field(default=None, repr=False)

    @property
    def box(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    @property
    def center(self) -> Tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────
def _iou(a: Tuple, b: Tuple) -> float:
    """Intersection-over-Union for two (x, y, w, h) boxes."""
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0]+a[2], a[1]+a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0]+b[2], b[1]+b[3]

    inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0, min(ay2, by2) - max(ay1, by1))
    inter   = inter_w * inter_h

    union = a[2]*a[3] + b[2]*b[3] - inter
    return inter / (union + 1e-6)


def _smooth(old: np.ndarray, new: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """Exponential moving average for bounding-box smoothing."""
    return alpha * new + (1 - alpha) * old


# ─────────────────────────────────────────────
#  Main class
# ─────────────────────────────────────────────
class FaceTracker:
    """
    Drop-in replacement for the original FaceTracker.

    detect_faces(frame) → List[TrackedFace]
        Each TrackedFace has: face_id, x, y, w, h, confidence, .box, .center

    Backward-compatible helper:
        detect_faces_raw(frame) → List[Tuple[x,y,w,h]]   (same as original)
    """

    IOU_MATCH_THRESHOLD = 0.30   # min overlap to match old↔new detection
    MAX_MISSED_FRAMES   = 8      # drop a face after this many missed frames
    SMOOTH_ALPHA        = 0.55   # lower = smoother but more lag (0.4–0.7)
    FACE_PAD            = 0.15   # fractional padding around detected box

    def __init__(
        self,
        model_selection: int = 1,          # 1 = better for > 2 m (classrooms)
        min_confidence:  float = 0.55,
        max_faces:       int = 10,
        pad_faces:       bool = True,
        debug:           bool = False,
    ):
        self.max_faces      = max_faces
        self.pad_faces      = pad_faces
        self.debug          = debug
        self.min_confidence = min_confidence

        self._tracked: List[TrackedFace] = []
        self._next_id = 0

        if HAS_MP:
            self._detector = mp_face_detection.FaceDetection(
                min_detection_confidence=min_confidence,
                model_selection=model_selection,   # ← was 0 (short range)
            )
            print(f"[FaceTracker] MediaPipe model_selection={model_selection}, "
                  f"min_conf={min_confidence}")
        else:
            self._detector = None
            self._cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            print("[FaceTracker] WARNING: MediaPipe not found — using Haar Cascades.")

    # ── Public API ───────────────────────────────────────────────────────────

    def detect_faces(self, frame: np.ndarray) -> List[TrackedFace]:
        """
        Main method. Returns a stable list of TrackedFace objects with
        consistent IDs across frames.
        """
        raw = self._raw_detections(frame)
        self._update_tracks(raw, frame.shape)
        return list(self._tracked)

    def detect_faces_raw(self, frame: np.ndarray) -> List[Tuple[int,int,int,int]]:
        """
        Backward-compatible: returns plain (x, y, w, h) tuples,
        same as the original detect_faces().
        """
        return [f.box for f in self.detect_faces(frame)]

    def get_face_roi(
        self,
        frame: np.ndarray,
        face: TrackedFace,
        pad: Optional[float] = None,
    ) -> np.ndarray:
        """
        Crop and return the face region from frame.
        pad overrides instance-level FACE_PAD if provided.
        """
        p   = pad if pad is not None else (self.FACE_PAD if self.pad_faces else 0.0)
        h_f, w_f = frame.shape[:2]
        x, y, w, h = face.box
        px, py = int(w * p), int(h * p)
        x1 = max(0, x - px);   y1 = max(0, y - py)
        x2 = min(w_f, x+w+px); y2 = min(h_f, y+h+py)
        return frame[y1:y2, x1:x2]

    def draw_faces(self, frame: np.ndarray) -> np.ndarray:
        """Draw bounding boxes + IDs + confidence on frame (non-destructive copy)."""
        out = frame.copy()
        for face in self._tracked:
            x, y, w, h = face.box
            color = (0, 220, 0)
            cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)
            label = f"#{face.face_id}  {face.confidence:.0%}"
            cv2.putText(out, label, (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        return out

    def reset(self):
        """Clear all tracked faces (call between sessions)."""
        self._tracked.clear()
        self._next_id = 0

    # ── Internal ─────────────────────────────────────────────────────────────

    def _raw_detections(self, frame: np.ndarray):
        """Returns list of (x, y, w, h, confidence) from detector."""
        detections = []
        h_f, w_f = frame.shape[:2]

        if HAS_MP:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self._detector.process(rgb)
            if results.detections:
                for det in results.detections:
                    conf = det.score[0] if det.score else 1.0
                    if conf < self.min_confidence:
                        continue
                    bb = det.location_data.relative_bounding_box
                    x = max(0, int(bb.xmin  * w_f))
                    y = max(0, int(bb.ymin  * h_f))
                    w = min(w_f - x, int(bb.width  * w_f))
                    h = min(h_f - y, int(bb.height * h_f))
                    if w > 0 and h > 0:
                        detections.append((x, y, w, h, float(conf)))
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
            )
            for (x, y, w, h) in faces:
                detections.append((x, y, w, h, 1.0))

        # Sort by confidence descending, cap at max_faces
        detections.sort(key=lambda d: d[4], reverse=True)
        return detections[:self.max_faces]

    def _update_tracks(self, detections, frame_shape):
        """
        Match new detections to existing tracks via IoU.
        Unmatched old tracks are aged; unmatched detections become new tracks.
        """
        matched_old  = set()
        matched_new  = set()

        # Match phase
        for new_idx, (nx, ny, nw, nh, nconf) in enumerate(detections):
            best_iou, best_old = 0.0, None
            for old_idx, track in enumerate(self._tracked):
                if old_idx in matched_old:
                    continue
                iou = _iou(track.box, (nx, ny, nw, nh))
                if iou > best_iou:
                    best_iou, best_old = iou, old_idx

            if best_old is not None and best_iou >= self.IOU_MATCH_THRESHOLD:
                # Update existing track with smoothed box
                t = self._tracked[best_old]
                old_box = np.array([t.x, t.y, t.w, t.h], dtype=float)
                new_box = np.array([nx, ny, nw, nh],       dtype=float)
                smooth  = _smooth(old_box, new_box, self.SMOOTH_ALPHA).astype(int)
                t.x, t.y, t.w, t.h = smooth
                t.confidence    = nconf
                t.missed_frames = 0
                matched_old.add(best_old)
                matched_new.add(new_idx)

        # New track for unmatched detections
        for new_idx, (nx, ny, nw, nh, nconf) in enumerate(detections):
            if new_idx not in matched_new:
                self._tracked.append(TrackedFace(
                    face_id=self._next_id,
                    x=nx, y=ny, w=nw, h=nh,
                    confidence=nconf,
                ))
                self._next_id += 1

        # Age unmatched old tracks; remove stale ones
        to_remove = []
        for old_idx, track in enumerate(self._tracked):
            if old_idx not in matched_old:
                track.missed_frames += 1
                if track.missed_frames > self.MAX_MISSED_FRAMES:
                    to_remove.append(old_idx)

        for idx in reversed(to_remove):
            if self.debug:
                print(f"[FaceTracker] Dropped face #{self._tracked[idx].face_id}")
            del self._tracked[idx]
"""
attention.py — Upgraded AttentionDetector
Replaces the basic face-ratio approach with a multi-signal fusion system:
  1. Eye Aspect Ratio (EAR)      — eye closure / drowsiness
  2. Gaze Direction              — is the student looking forward?
  3. Head Pose (Yaw/Pitch/Roll)  — head turned away or down?
  4. Composite weighted score    — smooth, continuous attention level

Requirements (add to requirements.txt):
    mediapipe>=0.10.0
    opencv-python
    numpy
    scipy
"""

import cv2
import numpy as np
from collections import deque

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("[AttentionDetector] WARNING: mediapipe not installed. "
          "Run: pip install mediapipe")


# ─────────────────────────────────────────────
#  MediaPipe Face Mesh landmark indices
# ─────────────────────────────────────────────
# Left eye
LEFT_EYE  = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE = [33,  7,   163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

# Minimal EAR landmarks (vertical / horizontal pairs)
LEFT_EAR_V  = [385, 380]   # top-bottom
LEFT_EAR_H  = [362, 263]   # left-right
RIGHT_EAR_V = [159, 145]
RIGHT_EAR_H = [33,  133]

# Iris centres (MediaPipe provides these when refine_landmarks=True)
LEFT_IRIS  = [473, 474, 475, 476, 477]
RIGHT_IRIS = [468, 469, 470, 471, 472]

# 3-D model points for head pose (nose, chin, eye corners, mouth corners)
MODEL_POINTS = np.array([
    (0.0,    0.0,    0.0),     # Nose tip        — landmark 1
    (0.0,   -63.6, -12.5),     # Chin             — landmark 152
    (-43.3,  32.7, -26.0),     # Left eye corner  — landmark 263
    (43.3,   32.7, -26.0),     # Right eye corner — landmark 33
    (-28.9, -28.9, -24.1),     # Left mouth       — landmark 287
    (28.9,  -28.9, -24.1),     # Right mouth      — landmark 57
], dtype=np.float64)

POSE_LANDMARK_IDS = [1, 152, 263, 33, 287, 57]


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────
def _ear(landmarks, v_ids, h_ids, img_w, img_h):
    """Compute Eye Aspect Ratio for one eye."""
    def px(idx):
        lm = landmarks[idx]
        return np.array([lm.x * img_w, lm.y * img_h])

    vertical   = np.linalg.norm(px(v_ids[0]) - px(v_ids[1]))
    horizontal = np.linalg.norm(px(h_ids[0]) - px(h_ids[1]))
    return vertical / (horizontal + 1e-6)


def _iris_offset(landmarks, iris_ids, eye_ids, img_w, img_h):
    """
    Returns (dx, dy) of iris centre relative to eye bounding box centre.
    Normalised to [-1, 1].  Large |dx| → looking left/right.
    """
    def px(idx):
        lm = landmarks[idx]
        return np.array([lm.x * img_w, lm.y * img_h])

    iris_centre = np.mean([px(i) for i in iris_ids], axis=0)
    eye_pts     = np.array([px(i) for i in eye_ids])
    eye_min, eye_max = eye_pts.min(axis=0), eye_pts.max(axis=0)
    eye_centre  = (eye_min + eye_max) / 2
    eye_size    = eye_max - eye_min + 1e-6

    offset = (iris_centre - eye_centre) / eye_size
    return float(offset[0]), float(offset[1])   # (dx, dy)


def _head_pose(landmarks, img_w, img_h):
    """
    Returns (yaw, pitch, roll) in degrees using solvePnP.
    yaw   > 0  → turned right,  < 0 → turned left
    pitch > 0  → looking up,    < 0 → looking down
    """
    image_points = np.array([
        [landmarks[idx].x * img_w, landmarks[idx].y * img_h]
        for idx in POSE_LANDMARK_IDS
    ], dtype=np.float64)

    focal   = img_w
    cam_mat = np.array([
        [focal, 0,     img_w / 2],
        [0,     focal, img_h / 2],
        [0,     0,     1        ],
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))

    ok, rot_vec, _ = cv2.solvePnP(
        MODEL_POINTS, image_points, cam_mat, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return 0.0, 0.0, 0.0

    rot_mat, _ = cv2.Rodrigues(rot_vec)
    sy = np.sqrt(rot_mat[0, 0] ** 2 + rot_mat[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = np.degrees(np.arctan2(-rot_mat[2, 0], sy))
        yaw   = np.degrees(np.arctan2( rot_mat[2, 1], rot_mat[2, 2]))
        roll  = np.degrees(np.arctan2( rot_mat[1, 0], rot_mat[0, 0]))
    else:
        pitch = np.degrees(np.arctan2(-rot_mat[2, 0], sy))
        yaw   = 0.0
        roll  = np.degrees(np.arctan2(-rot_mat[0, 1], rot_mat[1, 1]))

    return yaw, pitch, roll


# ─────────────────────────────────────────────
#  Main class
# ─────────────────────────────────────────────
class AttentionDetector:
    """
    Multi-signal attention detector.

    Usage (same interface as the original):
        detector = AttentionDetector()
        is_attentive = detector.detect(frame)   # pass full BGR frame
        score = detector.attention_score        # 0–100 float

    New public attributes:
        attention_score  — smoothed composite score (0 = asleep, 100 = fully attentive)
        signals          — dict with individual signal values for debugging/dashboard
    """

    # ── Thresholds (tune these for your classroom) ──────────────────────────
    EAR_THRESHOLD       = 0.20   # below → eye nearly closed
    GAZE_X_THRESHOLD    = 0.30   # iris offset > this → looking sideways
    GAZE_Y_THRESHOLD    = 0.25   # iris offset > this → looking up/down
    YAW_THRESHOLD       = 28.0   # degrees — head turned left/right
    PITCH_THRESHOLD     = 22.0   # degrees — head nodding / looking down

    # ── Weights for composite score ─────────────────────────────────────────
    W_EAR        = 0.30
    W_GAZE       = 0.35
    W_HEAD_POSE  = 0.35

    # ── Temporal smoothing window (frames) ──────────────────────────────────
    SMOOTH_WINDOW = 20

    def __init__(self, debug: bool = False):
        self.debug = debug
        self.attention_score: float = 100.0
        self.signals: dict = {}

        self._score_history = deque(maxlen=self.SMOOTH_WINDOW)

        if MEDIAPIPE_AVAILABLE:
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,   # enables iris landmarks
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        else:
            self._face_mesh = None

        # Fallback — original ratio-based detector kept for graceful degradation
        self._inattentive_frames = 0
        self._threshold = 100

    # ── Public API ───────────────────────────────────────────────────────────
    def detect(self, frame) -> bool:
        """
        Accepts a full BGR frame (numpy array).
        Returns True  → student is attentive
                False → student is inattentive
        Also updates self.attention_score (0–100).
        """
        if frame is None:
            self._push_score(0.0)
            return False

        if self._face_mesh is not None:
            return self._detect_mediapipe(frame)
        else:
            return self._detect_fallback(frame)

    # ── MediaPipe pipeline ───────────────────────────────────────────────────
    def _detect_mediapipe(self, frame) -> bool:
        img_h, img_w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            # No face detected
            self._push_score(0.0)
            self.signals = {"face_detected": False}
            return False

        lms = results.multi_face_landmarks[0].landmark

        # 1. Eye Aspect Ratio ────────────────────────────────────────────────
        left_ear  = _ear(lms, LEFT_EAR_V,  LEFT_EAR_H,  img_w, img_h)
        right_ear = _ear(lms, RIGHT_EAR_V, RIGHT_EAR_H, img_w, img_h)
        avg_ear   = (left_ear + right_ear) / 2

        ear_score = 1.0 if avg_ear >= self.EAR_THRESHOLD else (avg_ear / self.EAR_THRESHOLD)

        # 2. Gaze direction ──────────────────────────────────────────────────
        lx, ly = _iris_offset(lms, LEFT_IRIS,  LEFT_EYE,  img_w, img_h)
        rx, ry = _iris_offset(lms, RIGHT_IRIS, RIGHT_EYE, img_w, img_h)
        gaze_x = (abs(lx) + abs(rx)) / 2
        gaze_y = (abs(ly) + abs(ry)) / 2

        gaze_ok    = (gaze_x <= self.GAZE_X_THRESHOLD) and (gaze_y <= self.GAZE_Y_THRESHOLD)
        gaze_score = 1.0 if gaze_ok else max(
            0.0,
            1.0 - max(
                (gaze_x - self.GAZE_X_THRESHOLD) / self.GAZE_X_THRESHOLD,
                (gaze_y - self.GAZE_Y_THRESHOLD) / self.GAZE_Y_THRESHOLD,
            )
        )

        # 3. Head pose ───────────────────────────────────────────────────────
        yaw, pitch, roll = _head_pose(lms, img_w, img_h)
        yaw_ok   = abs(yaw)   <= self.YAW_THRESHOLD
        pitch_ok = abs(pitch) <= self.PITCH_THRESHOLD

        head_score = 1.0
        if not yaw_ok:
            head_score -= 0.5 * min(1.0, (abs(yaw)   - self.YAW_THRESHOLD)   / self.YAW_THRESHOLD)
        if not pitch_ok:
            head_score -= 0.5 * min(1.0, (abs(pitch) - self.PITCH_THRESHOLD) / self.PITCH_THRESHOLD)
        head_score = max(0.0, head_score)

        # 4. Composite score ─────────────────────────────────────────────────
        raw_score = (
            self.W_EAR       * ear_score   +
            self.W_GAZE      * gaze_score  +
            self.W_HEAD_POSE * head_score
        ) * 100.0

        self._push_score(raw_score)

        # 5. Store signals for dashboard / debug ─────────────────────────────
        self.signals = {
            "face_detected": True,
            "ear":           round(avg_ear,    3),
            "ear_score":     round(ear_score,  2),
            "gaze_x":        round(gaze_x,     3),
            "gaze_y":        round(gaze_y,     3),
            "gaze_score":    round(gaze_score, 2),
            "yaw":           round(yaw,        1),
            "pitch":         round(pitch,      1),
            "roll":          round(roll,       1),
            "head_score":    round(head_score, 2),
            "attention":     round(self.attention_score, 1),
        }

        if self.debug:
            print(f"[Attention] {self.signals}")

        return self.attention_score >= 50.0   # tuneable threshold

    # ── Fallback (original logic, graceful degradation) ─────────────────────
    def _detect_fallback(self, face_roi) -> bool:
        """Original ratio-based logic — used if MediaPipe is unavailable."""
        if face_roi is None:
            self._inattentive_frames += 1
        else:
            h, w = face_roi.shape[:2]
            ratio = w / (h + 1e-6)
            if ratio < 0.75 or ratio > 1.4:
                self._inattentive_frames += 1
            else:
                self._inattentive_frames = max(0, self._inattentive_frames - 2)

        attentive = self._inattentive_frames < self._threshold
        self._push_score(100.0 if attentive else 0.0)
        return attentive

    # ── Internal helpers ─────────────────────────────────────────────────────
    def _push_score(self, score: float):
        self._score_history.append(score)
        self.attention_score = float(np.mean(self._score_history))

    def reset(self):
        """Reset all state (call between students or sessions)."""
        self._score_history.clear()
        self._inattentive_frames = 0
        self.attention_score = 100.0
        self.signals = {}

    def draw_debug(self, frame) -> np.ndarray:
        """
        Draws attention score + signal bars onto the frame.
        Returns the annotated frame.
        """
        s = self.signals
        if not s.get("face_detected", False):
            cv2.putText(frame, "NO FACE", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            return frame

        score = self.attention_score
        color = (0, 255, 0) if score >= 70 else (0, 165, 255) if score >= 40 else (0, 0, 255)

        # Score bar
        bar_w = int(score / 100 * 200)
        cv2.rectangle(frame, (10, 10), (210, 35), (50, 50, 50), -1)
        cv2.rectangle(frame, (10, 10), (10 + bar_w, 35), color, -1)
        cv2.putText(frame, f"Attention: {score:.0f}%", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Individual signals
        lines = [
            f"EAR: {s.get('ear', 0):.2f}  (score {s.get('ear_score', 0):.2f})",
            f"Gaze X/Y: {s.get('gaze_x', 0):.2f} / {s.get('gaze_y', 0):.2f}",
            f"Yaw: {s.get('yaw', 0):.1f}  Pitch: {s.get('pitch', 0):.1f}",
        ]
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (10, 85 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        return frame
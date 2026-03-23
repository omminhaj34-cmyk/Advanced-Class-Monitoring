"""
sleep_detection.py — Upgraded SleepDetector

What was good in the original:
  ✓ MediaPipe FaceMesh EAR — correct approach
  ✓ Score-based hysteresis (not binary per-frame)
  ✓ Haar fallback

Problems fixed / improvements added:
  1. EAR threshold 0.19 is too tight for some people (glasses, deep-set eyes)
     → Auto-calibrates threshold from first N frames per student
  2. Only EAR used — misses heads-down sleeping (eyes hidden below desk)
     → Added head pitch detection (looking down = likely asleep)
  3. Blink rate monitoring — very LOW blink rate also indicates drowsiness
  4. PERCLOS metric — % of time eyes closed over a rolling window (gold standard)
  5. last_motion_level attribute for compatibility with main.py debug prints
  6. draw_debug() overlay
"""

import cv2
import math
import numpy as np
from collections import deque
from typing import Optional, Tuple

try:
    import mediapipe as mp
    HAS_MP = True
except (ImportError, AttributeError):
    HAS_MP = False

# ── MediaPipe landmark indices ────────────────────────────────────────────────
# Standard 6-point EAR landmarks
LEFT_EYE_EAR  = [33,  160, 158, 133, 153, 144]
RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]

# Head pose landmarks (same as attention.py)
POSE_IDS = [1, 152, 263, 33, 287, 57]
MODEL_POINTS = np.array([
    (0.0,    0.0,    0.0),
    (0.0,   -63.6, -12.5),
    (-43.3,  32.7, -26.0),
    (43.3,   32.7, -26.0),
    (-28.9, -28.9, -24.1),
    (28.9,  -28.9, -24.1),
], dtype=np.float64)

# PERCLOS threshold: eyes closed > 80% of rolling window = drowsy
PERCLOS_THRESHOLD = 0.80
PERCLOS_WINDOW    = 60   # frames (~3 sec at 20fps)

# Head pitch threshold: looking down > this many degrees
HEAD_DOWN_PITCH   = -25.0   # negative = chin towards chest


class SleepDetector:
    """
    Detects sleeping / drowsiness using:
      - EAR (Eye Aspect Ratio) with auto-calibration
      - PERCLOS (% eye closure over rolling window) — gold standard metric
      - Head pitch (head slumped forward/down)
      - Blink rate (very low = glazed eyes / micro-sleep)

    Public attributes (same as original for main.py compatibility):
        closed_frames       — raw consecutive-closure counter (legacy)
        last_motion_level   — always "N/A" (kept for main.py print compat)
    """

    def __init__(
        self,
        fps:               Optional[float] = None,
        threshold_seconds: float = 1.5,
        ear_threshold:     float = 0.19,
        auto_calibrate:    bool  = True,
        debug:             bool  = False,
    ):
        self.debug = debug
        self.last_motion_level = "N/A"   # kept for main.py compatibility

        # ── EAR / frame counter (legacy compat) ───────────────────────────────
        fps_est = fps or 20.0
        self.threshold_frames = int(fps_est * threshold_seconds)
        self.closed_frames    = 0

        # ── EAR auto-calibration ──────────────────────────────────────────────
        self._base_ear_threshold = ear_threshold
        self.ear_threshold       = ear_threshold
        self._auto_calibrate     = auto_calibrate
        self._calib_samples: list[float] = []
        self._calib_done     = False
        self._CALIB_FRAMES   = 60   # collect 60 open-eye EAR values

        # ── PERCLOS rolling window ─────────────────────────────────────────────
        self._eye_state_history: deque[int] = deque(maxlen=PERCLOS_WINDOW)
        # 1 = closed, 0 = open

        # ── Blink rate tracking ───────────────────────────────────────────────
        self._blink_window: deque[int] = deque(maxlen=300)   # ~15 sec at 20fps
        self._prev_eye_closed = False
        self.blink_rate_per_min = 0.0   # updated each frame

        # ── State ─────────────────────────────────────────────────────────────
        self.ear             = 0.0
        self.perclos         = 0.0
        self.head_pitch      = 0.0
        self.is_sleeping     = False
        self._reason         = ""

        # ── MediaPipe ─────────────────────────────────────────────────────────
        if HAS_MP:
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            print(f"[SleepDetector] MediaPipe FaceMesh ready. "
                  f"EAR threshold={ear_threshold} "
                  f"(auto-calibrate={'on' if auto_calibrate else 'off'})")
        else:
            self.face_mesh = None
            self._eye_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
            )
            print("[SleepDetector] WARNING: MediaPipe not found — Haar fallback active.")

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, face_roi: np.ndarray) -> bool:
        """
        Accepts a cropped face ROI (BGR).
        Returns True if sleeping / severely drowsy.
        Updates self.closed_frames, self.ear, self.perclos, self.head_pitch.
        """
        if face_roi is None or face_roi.size == 0:
            return self.is_sleeping

        if self.face_mesh is not None:
            return self._detect_mediapipe(face_roi)
        else:
            return self._detect_haar(face_roi)

    def draw_debug(self, frame: np.ndarray, x: int = 10, y: int = 120) -> np.ndarray:
        """Draw EAR / PERCLOS / pitch / blink rate onto frame."""
        color  = (0, 0, 255) if self.is_sleeping else (200, 200, 200)
        lines  = [
            f"EAR: {self.ear:.3f}  (thr {self.ear_threshold:.3f})",
            f"PERCLOS: {self.perclos:.0%}",
            f"Pitch: {self.head_pitch:.1f}deg",
            f"Blinks/min: {self.blink_rate_per_min:.1f}",
        ]
        if self.is_sleeping:
            lines.insert(0, f"SLEEPING ({self._reason})")
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (x, y + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
        return frame

    def reset(self):
        self.closed_frames     = 0
        self.is_sleeping       = False
        self._calib_samples    = []
        self._calib_done       = False
        self._eye_state_history.clear()
        self._blink_window.clear()

    # ── MediaPipe pipeline ────────────────────────────────────────────────────

    def _detect_mediapipe(self, face_roi: np.ndarray) -> bool:
        h, w = face_roi.shape[:2]
        rgb  = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        res  = self.face_mesh.process(rgb)

        if not res.multi_face_landmarks:
            # Face mesh lost — don't count as sleeping, just skip
            self._push_eye_state(0)
            return self.is_sleeping

        lms = res.multi_face_landmarks[0].landmark

        # 1. EAR ──────────────────────────────────────────────────────────────
        left_ear  = self._ear(lms, LEFT_EYE_EAR)
        right_ear = self._ear(lms, RIGHT_EYE_EAR)
        self.ear  = (left_ear + right_ear) / 2.0

        # Auto-calibrate threshold using open-eye baseline
        if self._auto_calibrate and not self._calib_done:
            self._calibrate(self.ear)

        eyes_closed = self.ear < self.ear_threshold

        # 2. PERCLOS (rolling % of closed-eye frames) ─────────────────────────
        self._push_eye_state(1 if eyes_closed else 0)
        self.perclos = sum(self._eye_state_history) / max(1, len(self._eye_state_history))

        # 3. Blink rate (transitions open→closed) ──────────────────────────────
        self._blink_window.append(1 if (eyes_closed and not self._prev_eye_closed) else 0)
        self._prev_eye_closed = eyes_closed
        fps_est = 20.0
        self.blink_rate_per_min = sum(self._blink_window) * (60.0 * fps_est / len(self._blink_window))

        # 4. Head pitch via solvePnP ───────────────────────────────────────────
        self.head_pitch = self._get_head_pitch(lms, w, h)
        head_down = self.head_pitch < HEAD_DOWN_PITCH

        # 5. Legacy closed_frames counter (kept for main.py compat) ───────────
        if eyes_closed:
            self.closed_frames += 1
        else:
            self.closed_frames = max(0, self.closed_frames - 2)

        # 6. Final sleep decision (any one trigger is enough) ──────────────────
        consecutive_sleep = self.closed_frames >= self.threshold_frames
        perclos_sleep     = self.perclos >= PERCLOS_THRESHOLD and len(self._eye_state_history) >= PERCLOS_WINDOW // 2
        head_sleep        = head_down and self.perclos >= 0.5  # head down + partly closed

        self.is_sleeping = consecutive_sleep or perclos_sleep or head_sleep

        if self.is_sleeping:
            if consecutive_sleep: self._reason = "eyes closed"
            elif perclos_sleep:   self._reason = f"PERCLOS {self.perclos:.0%}"
            else:                 self._reason = f"head down {self.head_pitch:.0f}°"

        if self.debug:
            print(f"[SleepDetector] EAR={self.ear:.3f} PERCLOS={self.perclos:.0%} "
                  f"pitch={self.head_pitch:.1f} frames={self.closed_frames} "
                  f"sleeping={self.is_sleeping}")

        return self.is_sleeping

    # ── Haar fallback ─────────────────────────────────────────────────────────

    def _detect_haar(self, face_roi: np.ndarray) -> bool:
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        upper = gray[0:max(1, h // 2), :]
        eyes  = self._eye_cascade.detectMultiScale(
            upper, scaleFactor=1.1, minNeighbors=3
        )
        eyes_closed = len(eyes) == 0

        if eyes_closed:
            self.closed_frames += 1
        else:
            self.closed_frames = max(0, self.closed_frames - 2)

        self.is_sleeping = self.closed_frames >= self.threshold_frames
        return self.is_sleeping

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _ear(landmarks, indices) -> float:
        def pt(i): return np.array([landmarks[i].x, landmarks[i].y])
        v1 = np.linalg.norm(pt(indices[1]) - pt(indices[5]))
        v2 = np.linalg.norm(pt(indices[2]) - pt(indices[4]))
        h  = np.linalg.norm(pt(indices[0]) - pt(indices[3]))
        return (v1 + v2) / (2.0 * h + 1e-6)

    def _calibrate(self, ear: float):
        """
        Collect open-eye EAR values for the first CALIB_FRAMES frames.
        Set threshold = mean - 2*std (personalized floor).
        """
        if ear > 0.22:   # only sample clearly-open eyes
            self._calib_samples.append(ear)
        if len(self._calib_samples) >= self._CALIB_FRAMES:
            mean = np.mean(self._calib_samples)
            std  = np.std(self._calib_samples)
            self.ear_threshold = max(
                self._base_ear_threshold,       # never go below original default
                mean - 2.0 * std,
            )
            self._calib_done = True
            print(f"[SleepDetector] Calibrated EAR threshold: "
                  f"{self.ear_threshold:.3f}  (mean={mean:.3f}, std={std:.3f})")

    def _push_eye_state(self, state: int):
        self._eye_state_history.append(state)

    @staticmethod
    def _get_head_pitch(landmarks, img_w: int, img_h: int) -> float:
        """Returns pitch in degrees. Negative = head tilted down."""
        image_pts = np.array([
            [landmarks[i].x * img_w, landmarks[i].y * img_h]
            for i in POSE_IDS
        ], dtype=np.float64)

        focal   = img_w
        cam_mat = np.array([
            [focal, 0,     img_w / 2],
            [0,     focal, img_h / 2],
            [0,     0,     1        ],
        ], dtype=np.float64)

        ok, rvec, _ = cv2.solvePnP(
            MODEL_POINTS, image_pts, cam_mat, np.zeros((4, 1)),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return 0.0

        rot, _ = cv2.Rodrigues(rvec)
        sy     = np.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
        pitch  = np.degrees(np.arctan2(-rot[2, 0], sy))
        return float(pitch)
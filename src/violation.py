"""
violation.py — Upgraded ViolationLogger

Problems fixed vs original:
  1. allowed() marks the time BEFORE the image is saved — if save() fails,
     the cooldown is consumed and the violation is silently lost
  2. Single global cooldown — sleeping should cooldown differently than writing
  3. bbox parameter is accepted but never used — full frame saved always,
     no way to see which student triggered it
  4. No CSV log — violations only exist as loose image files
  5. No session summary — can't report "Student slept 4 times" at end
  6. Filename collisions possible if two violations fire in the same second

Improvements:
  - Per-type cooldowns (configurable)
  - Annotated crop saved alongside full frame
  - CSV log with timestamp, type, student ID, confidence, filepath
  - Session summary: counts per type
  - allowed() no longer consumes cooldown — only save() does
  - Thread-safe (ViolationLogger shared across detection modules)
"""

import cv2
import csv
import os
import time
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

PROJECT_ROOT   = Path(__file__).resolve().parents[1]
VIOLATIONS_DIR = PROJECT_ROOT / "violations"
LOG_PATH       = PROJECT_ROOT / "logs" / "violations.csv"

# Per-type cooldowns in seconds (override per instance if needed)
DEFAULT_COOLDOWNS = {
    "sleeping":      30,
    "not_attentive": 20,
    "attention":     20,
    "mobile":        25,
    "writing":       60,
    "_default":      20,
}


class ViolationLogger:
    """
    Logs classroom violations as annotated images + CSV entries.

    Usage (identical to original):
        logger = ViolationLogger()
        if logger.allowed("sleeping"):
            path = logger.save(frame, (x, y, w, h), "sleeping")

    New optional args for save():
        logger.save(frame, bbox, "sleeping",
                    student_id=face.face_id,
                    confidence=0.92)

    End of session:
        logger.summary()   → prints per-type counts
    """

    def __init__(
        self,
        violations_dir: Optional[str] = None,
        cooldowns:      Optional[dict] = None,
        save_crop:      bool = True,
        debug:          bool = False,
    ):
        self.debug     = debug
        self.save_crop = save_crop

        # Directories
        self._vdir = Path(violations_dir) if violations_dir else VIOLATIONS_DIR
        self._vdir.mkdir(parents=True, exist_ok=True)

        # CSV log
        self._log_path = LOG_PATH
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_csv_header()

        # Cooldowns
        self._cooldowns = {**DEFAULT_COOLDOWNS, **(cooldowns or {})}

        # State  {violation_type: last_SAVE_time}
        # NOTE: time is recorded in save(), not allowed()
        self._last_save: dict[str, float] = {}
        self._lock = threading.Lock()

        # Session counters
        self._counts: dict[str, int] = {}

        print(f"[ViolationLogger] Saving to: {self._vdir}")

    # ── Public API ────────────────────────────────────────────────────────────

    def allowed(self, violation_type: str) -> bool:
        """
        Returns True if enough time has passed since the LAST SUCCESSFUL SAVE
        for this violation type. Does NOT consume the cooldown — save() does.
        """
        with self._lock:
            cooldown = self._cooldowns.get(violation_type,
                                           self._cooldowns["_default"])
            last     = self._last_save.get(violation_type, 0.0)
            ok       = (time.time() - last) >= cooldown

        if self.debug and not ok:
            remaining = cooldown - (time.time() - last)
            print(f"[ViolationLogger] '{violation_type}' blocked — "
                  f"{remaining:.0f}s cooldown remaining")
        return ok

    def save(
        self,
        frame,
        bbox:          Tuple[int, int, int, int],
        violation_type: str,
        student_id:    Optional[int]   = None,
        confidence:    Optional[float] = None,
    ) -> Optional[str]:
        """
        Save an annotated violation image and log it to CSV.
        Returns the saved filepath, or None on failure.
        Cooldown is consumed only on successful save.
        """
        try:
            filepath = self._write_image(frame, bbox, violation_type, student_id, confidence)
        except Exception as e:
            print(f"[ViolationLogger] Failed to save '{violation_type}': {e}")
            return None

        # Consume cooldown only after successful write
        with self._lock:
            self._last_save[violation_type] = time.time()
            self._counts[violation_type] = self._counts.get(violation_type, 0) + 1

        self._append_csv(violation_type, student_id, confidence, filepath)

        if self.debug:
            print(f"[ViolationLogger] Saved {violation_type} → {filepath}")

        return str(filepath)

    def summary(self) -> dict:
        """Print and return session violation counts."""
        print("\n── Violation Summary ───────────────────────────")
        total = 0
        with self._lock:
            counts = dict(self._counts)
        for vtype, count in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"  {vtype:<20} {count:>4} event(s)")
            total += count
        print(f"  {'TOTAL':<20} {total:>4}")
        print("────────────────────────────────────────────────\n")
        return counts

    def reset_cooldown(self, violation_type: str):
        """Force-reset a specific cooldown (useful for testing)."""
        with self._lock:
            self._last_save.pop(violation_type, None)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _write_image(
        self,
        frame,
        bbox:           Tuple[int, int, int, int],
        violation_type: str,
        student_id:     Optional[int],
        confidence:     Optional[float],
    ) -> Path:
        """
        Saves two files:
          1. Full annotated frame  → violations/{type}_{uid}.jpg
          2. Cropped face region   → violations/{type}_{uid}_crop.jpg  (if save_crop)
        Returns path of the full frame.
        """
        uid       = uuid.uuid4().hex[:8]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        basename  = f"{violation_type}_{timestamp}_{uid}"

        # ── Annotate full frame ───────────────────────────────────────────────
        annotated = frame.copy()
        x, y, w, h = bbox

        # Bounding box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)

        # Label
        parts = [violation_type.upper().replace("_", " ")]
        if student_id is not None:
            parts.append(f"ID#{student_id}")
        if confidence is not None:
            parts.append(f"{confidence:.0%}")
        parts.append(datetime.now().strftime("%H:%M:%S"))
        label = "  ".join(parts)

        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(annotated, (x, y - lh - 8), (x + lw + 4, y), (0, 0, 200), -1)
        cv2.putText(annotated, label, (x + 2, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        full_path = self._vdir / f"{basename}.jpg"
        cv2.imwrite(str(full_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])

        # ── Save face crop ────────────────────────────────────────────────────
        if self.save_crop and w > 0 and h > 0:
            fh, fw = frame.shape[:2]
            x1 = max(0, x);      y1 = max(0, y)
            x2 = min(fw, x + w); y2 = min(fh, y + h)
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                crop_path = self._vdir / f"{basename}_crop.jpg"
                cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])

        return full_path

    def _ensure_csv_header(self):
        if not self._log_path.exists():
            with open(self._log_path, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["timestamp", "type", "student_id", "confidence", "filepath"]
                )

    def _append_csv(
        self,
        violation_type: str,
        student_id:     Optional[int],
        confidence:     Optional[float],
        filepath:       Path,
    ):
        try:
            with open(self._log_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    datetime.now().isoformat(timespec="seconds"),
                    violation_type,
                    student_id if student_id is not None else "",
                    f"{confidence:.2f}" if confidence is not None else "",
                    str(filepath),
                ])
        except Exception as e:
            print(f"[ViolationLogger] CSV write failed: {e}")
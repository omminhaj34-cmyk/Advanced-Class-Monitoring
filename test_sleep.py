"""
test_sleep.py — Fixed SleepDetector tests

Problems with the original:
  1. Passes a plain grey/noise frame — MediaPipe finds no face landmarks,
     so detect() returns early without ever incrementing closed_frames.
     Sleep is NEVER triggered. The test always passes vacuously.
  2. Tests only the legacy motion-based path, not EAR / PERCLOS / head-pose.
  3. No assertions — just prints, so failures are invisible in CI.

This file tests the upgraded SleepDetector with real synthetic face data
by mocking the MediaPipe landmark output directly, which is the only way
to unit-test landmark-driven logic without a real webcam.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.sleep_detection import SleepDetector

# ─────────────────────────────────────────────────────────────────────────────
#  Helpers to build fake MediaPipe landmark objects
# ─────────────────────────────────────────────────────────────────────────────

class _FakeLandmark:
    """Minimal stand-in for mediapipe.framework.formats.landmark_pb2.NormalizedLandmark"""
    def __init__(self, x=0.5, y=0.5, z=0.0, visibility=1.0):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


def _make_landmarks(n=478):
    """Return a list of n default landmarks (face centre)."""
    return [_FakeLandmark() for _ in range(n)]


def _set_ear(landmarks, open_: bool):
    """
    Patch the 6 EAR landmark positions for both eyes to simulate
    open (EAR ≈ 0.30) or closed (EAR ≈ 0.10) eyes.

    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    Indices: LEFT_EYE [33,160,158,133,153,144], RIGHT_EYE [362,385,387,263,373,380]
    """
    LEFT  = [33, 160, 158, 133, 153, 144]
    RIGHT = [362, 385, 387, 263, 373, 380]

    if open_:
        # horizontal distance = 0.10, vertical distance each = 0.015
        # EAR = (0.015 + 0.015) / (2 * 0.10) = 0.15 / 0.20 = 0.30  ✓ open
        v_gap = 0.015
    else:
        # vertical distance = 0.003  →  EAR ≈ 0.03  ✓ closed
        v_gap = 0.003

    for indices in (LEFT, RIGHT):
        p1, p2, p3, p4, p5, p6 = indices
        cx, cy = 0.5, 0.5
        h = 0.05   # half horizontal span

        landmarks[p1] = _FakeLandmark(cx - h, cy)   # left corner
        landmarks[p4] = _FakeLandmark(cx + h, cy)   # right corner
        landmarks[p2] = _FakeLandmark(cx, cy - v_gap)  # top1
        landmarks[p6] = _FakeLandmark(cx, cy + v_gap)  # bottom1
        landmarks[p3] = _FakeLandmark(cx, cy - v_gap)  # top2
        landmarks[p5] = _FakeLandmark(cx, cy + v_gap)  # bottom2


class _FakeFaceResult:
    """Mimics mediapipe FaceMesh result with one face."""
    def __init__(self, landmarks):
        class _FaceLandmarks:
            def __init__(self, lms):
                self.landmark = lms
        self.multi_face_landmarks = [_FaceLandmarks(landmarks)]


class _NoFaceResult:
    multi_face_landmarks = None


# ─────────────────────────────────────────────────────────────────────────────
#  Patch helper: replace face_mesh.process to return synthetic data
# ─────────────────────────────────────────────────────────────────────────────

def _patch_face_mesh(sd: SleepDetector, open_eyes: bool):
    """Make face_mesh.process() always return synthetic open/closed eye data."""
    lms = _make_landmarks(478)
    _set_ear(lms, open_=open_eyes)
    result = _FakeFaceResult(lms)
    sd.face_mesh.process = lambda _: result


def _patch_no_face(sd: SleepDetector):
    sd.face_mesh.process = lambda _: _NoFaceResult()


DUMMY_FRAME = np.zeros((400, 400, 3), dtype=np.uint8)

# ─────────────────────────────────────────────────────────────────────────────
#  Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_open_eyes_never_sleep():
    """Open eyes should never trigger sleep regardless of frame count."""
    print("\n[TEST] Open eyes — should never sleep")
    sd = SleepDetector(debug=False)
    if sd.face_mesh is None:
        print("  SKIP — MediaPipe not available")
        return

    _patch_face_mesh(sd, open_eyes=True)
    for i in range(60):
        result = sd.detect(DUMMY_FRAME)
        assert not result, f"Frame {i}: falsely triggered sleep with open eyes!"
    print("  PASS — 60 open-eye frames, no sleep triggered")


def test_closed_eyes_trigger_sleep():
    """Sustained closed eyes must trigger sleep within threshold_frames."""
    print("\n[TEST] Closed eyes — should trigger sleep")
    sd = SleepDetector(fps=20, threshold_seconds=1.5, debug=False)
    if sd.face_mesh is None:
        print("  SKIP — MediaPipe not available")
        return

    _patch_face_mesh(sd, open_eyes=False)
    triggered_at = None
    for i in range(60):
        result = sd.detect(DUMMY_FRAME)
        if result and triggered_at is None:
            triggered_at = i

    assert triggered_at is not None, "Sleep never triggered with 60 closed-eye frames!"
    assert triggered_at <= sd.threshold_frames + 5, \
        f"Sleep triggered too late at frame {triggered_at} (threshold={sd.threshold_frames})"
    print(f"  PASS — sleep triggered at frame {triggered_at} "
          f"(threshold={sd.threshold_frames})")


def test_blink_does_not_trigger_sleep():
    """A single blink (3 frames closed) must NOT trigger sleep."""
    print("\n[TEST] Single blink — should NOT trigger sleep")
    sd = SleepDetector(fps=20, threshold_seconds=1.5, debug=False)
    if sd.face_mesh is None:
        print("  SKIP — MediaPipe not available")
        return

    _patch_face_mesh(sd, open_eyes=True)
    for _ in range(10):
        sd.detect(DUMMY_FRAME)

    # Simulate a blink: 3 closed frames
    _patch_face_mesh(sd, open_eyes=False)
    for _ in range(3):
        sd.detect(DUMMY_FRAME)

    # Eyes open again
    _patch_face_mesh(sd, open_eyes=True)
    for i in range(10):
        result = sd.detect(DUMMY_FRAME)
        assert not result, f"Frame {i}: blink falsely triggered sleep!"

    print("  PASS — 3-frame blink did not trigger sleep")


def test_wakeup_after_sleep():
    """After sleep is triggered, sustained open eyes must clear it."""
    print("\n[TEST] Wake-up after sleep")
    sd = SleepDetector(fps=20, threshold_seconds=1.5, debug=False)
    if sd.face_mesh is None:
        print("  SKIP — MediaPipe not available")
        return

    # Trigger sleep
    _patch_face_mesh(sd, open_eyes=False)
    for _ in range(40):
        sd.detect(DUMMY_FRAME)

    assert sd.is_sleeping, "Precondition failed: sleep not triggered"

    # Open eyes — should recover
    _patch_face_mesh(sd, open_eyes=True)
    cleared_at = None
    for i in range(60):
        result = sd.detect(DUMMY_FRAME)
        if not result:
            cleared_at = i
            break

    assert cleared_at is not None, "Sleep never cleared after eyes opened!"
    print(f"  PASS — sleep cleared at frame {cleared_at} after eyes opened")


def test_perclos_triggers_drowsiness():
    """
    Even without a long consecutive run, PERCLOS should trigger
    if eyes are closed > 80% of the rolling window.
    Pattern: 4 closed, 1 open, 4 closed, 1 open ... (80% closed)
    """
    print("\n[TEST] PERCLOS — intermittent closure at 80% rate")
    sd = SleepDetector(fps=20, threshold_seconds=5.0, debug=False)
    # threshold_seconds=5.0 → consecutive-only would need 100 frames
    # PERCLOS window is 60 frames → should trigger much sooner
    if sd.face_mesh is None:
        print("  SKIP — MediaPipe not available")
        return

    triggered = False
    for i in range(120):
        # 4 frames closed, 1 frame open → 80% PERCLOS
        closed = (i % 5) != 0
        _patch_face_mesh(sd, open_eyes=not closed)
        result = sd.detect(DUMMY_FRAME)
        if result:
            triggered = True
            print(f"  PASS — PERCLOS drowsiness triggered at frame {i}")
            break

    assert triggered, "PERCLOS never triggered at 80% eye-closure rate!"


def test_no_face_does_not_crash():
    """No face in frame should return current state without crashing."""
    print("\n[TEST] No face in frame — should not crash")
    sd = SleepDetector(debug=False)
    if sd.face_mesh is None:
        print("  SKIP — MediaPipe not available")
        return

    _patch_no_face(sd)
    for i in range(20):
        try:
            sd.detect(DUMMY_FRAME)
        except Exception as e:
            assert False, f"Frame {i}: crashed with no face: {e}"
    print("  PASS — 20 no-face frames handled without crash")


def test_reset_clears_state():
    """reset() must fully clear sleep state."""
    print("\n[TEST] reset() clears state")
    sd = SleepDetector(fps=20, threshold_seconds=1.5, debug=False)
    if sd.face_mesh is None:
        print("  SKIP — MediaPipe not available")
        return

    _patch_face_mesh(sd, open_eyes=False)
    for _ in range(40):
        sd.detect(DUMMY_FRAME)

    assert sd.is_sleeping, "Precondition: sleep not triggered before reset"
    sd.reset()
    assert not sd.is_sleeping,   "is_sleeping not cleared after reset()"
    assert sd.closed_frames == 0, "closed_frames not cleared after reset()"
    print("  PASS — reset() fully clears state")


# ─────────────────────────────────────────────────────────────────────────────
#  Runner
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_open_eyes_never_sleep,
        test_closed_eyes_trigger_sleep,
        test_blink_does_not_trigger_sleep,
        test_wakeup_after_sleep,
        test_perclos_triggers_drowsiness,
        test_no_face_does_not_crash,
        test_reset_clears_state,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"  FAIL — {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR — {type(e).__name__}: {e}")
            failed += 1

    print(f"\n{'='*48}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    print('='*48)
    sys.exit(0 if failed == 0 else 1)
import cv2

from src.face_tracker import FaceTracker
from src.sleep_detection import SleepDetector
from src.attention import AttentionDetector
from src.mobile_detection import MobileDetector
from src.violation import ViolationLogger
from src.notifier import WhatsAppNotifier

# =========================
# INITIALIZATION
# =========================
video_source = 0

if isinstance(video_source, int):
    if video_source == 0:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
    else:
        print("Scanning for DroidCam Virtual Camera...")
        cap = None
        for i in range(1, 4):
            temp_cap = cv2.VideoCapture(i)
            if temp_cap.isOpened():
                print(f"Successfully connected to Virtual Camera at index {i}")
                cap = temp_cap
                break
            temp_cap.release()
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(video_source)
else:
    cap = cv2.VideoCapture(video_source)

if not cap.isOpened():
    print(f"Error: Could not open video source: {video_source}")
    exit(1)

# ── Module init ──────────────────────────────────────────────────────────────
#   FaceTracker now uses model_selection=1 (room-scale) + IoU tracking
face_tracker       = FaceTracker(model_selection=1, pad_faces=True, debug=False)
sleep_detector     = SleepDetector()
attention_detector = AttentionDetector(debug=False)
mobile_detector    = MobileDetector()

logger             = ViolationLogger()
notifier           = WhatsAppNotifier()

print("=== Classroom Monitoring Started ===")

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ── Per-frame detections (not per-face) ──────────────────────────────────
    mobile_present  = mobile_detector.detect(frame)
    

    # ── Face tracking — returns List[TrackedFace] with stable IDs ────────────
    #   Each TrackedFace has: .face_id, .x, .y, .w, .h, .confidence, .box
    faces = face_tracker.detect_faces(frame)

    # ── No face in frame ─────────────────────────────────────────────────────
    if len(faces) == 0:
        # Pass full frame; AttentionDetector handles the no-face case internally
        attention_detector.detect(frame)
        score = attention_detector.attention_score

        cv2.putText(frame, f"NO FACE  |  Attention: {score:.0f}%",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

        if score < 50 and logger.allowed("attention"):
            image_path = logger.save(frame, (0, 0, frame.shape[1], frame.shape[0]), "not_attentive")
            notifier.send("Not attentive — face missing", image_path)

    # ── Per-face processing ───────────────────────────────────────────────────
    for face in faces:
        x, y, w, h = face.box

        # Cropped face region (with padding applied by FaceTracker)
        face_roi = face_tracker.get_face_roi(frame, face)
        if face_roi is None or face_roi.size == 0:
            continue

        # ── SLEEP DETECTION (uses face ROI) ──────────────────────────────────
        sleeping = sleep_detector.detect(face_roi)
        print(f"[#{face.face_id}] Motion: {getattr(sleep_detector, 'last_motion_level', 'N/A')} | "
              f"Sleeping: {sleeping} | Closed frames: {sleep_detector.closed_frames}")

        if sleeping:
            cv2.putText(frame, f"#{face.face_id} SLEEPING",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if logger.allowed("sleeping"):
                image_path = logger.save(frame, (x, y, w, h), "sleeping")
                notifier.send(f"Student #{face.face_id} sleeping", image_path)

        # ── ATTENTION DETECTION (uses full frame — MediaPipe needs it) ────────
        #   NOTE: pass `frame`, NOT `face_roi` — the upgraded AttentionDetector
        #         runs MediaPipe Face Mesh on the full frame for accurate
        #         gaze + head pose estimation.
        attentive = attention_detector.detect(frame)
        score     = attention_detector.attention_score

        print(f"[#{face.face_id}] Attention: {score:.1f}%  |  Signals: {attention_detector.signals}")

        # Colour-coded score label: green ≥70, orange ≥40, red <40
        if score >= 70:
            att_color = (0, 220, 0)
        elif score >= 40:
            att_color = (0, 165, 255)
        else:
            att_color = (0, 0, 255)

        cv2.putText(frame, f"#{face.face_id} Attn: {score:.0f}%",
                    (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, att_color, 2)

        if not attentive:
            if logger.allowed("attention"):
                image_path = logger.save(frame, (x, y, w, h), "not_attentive")
                notifier.send(f"Student #{face.face_id} not attentive ({score:.0f}%)", image_path)

        # ── MOBILE DETECTION ─────────────────────────────────────────────────
        if mobile_present:
            cv2.putText(frame, "MOBILE DETECTED",
                        (x, y - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if logger.allowed("mobile"):
                image_path = logger.save(frame, (x, y, w, h), "mobile")
                notifier.send(f"Student #{face.face_id} using mobile", image_path)

        # ── WRITING DETECTION ────────────────────────────────────────────────
       
            if logger.allowed("writing"):
                image_path = logger.save(frame, (x, y, w, h), "writing")
                # notifier.send("Writing detected", image_path)  # uncomment if needed

    # ── Draw face boxes with IDs (from upgraded FaceTracker) ─────────────────
    frame = face_tracker.draw_faces(frame)

    # ── Draw attention signal overlay (EAR, gaze, head pose) ─────────────────
    frame = attention_detector.draw_debug(frame)

    # ── Display ───────────────────────────────────────────────────────────────
    cv2.imshow("AI Classroom Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# CLEANUP
# =========================
cap.release()
cv2.destroyAllWindows()
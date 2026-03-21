import cv2

from face_tracker import FaceTracker
from sleep_detection import SleepDetector
from attention import AttentionDetector
from mobile_detection import MobileDetector
from writing_detection import WritingDetector
from violation import ViolationLogger
from notifier import WhatsAppNotifier

# =========================
# INITIALIZATION
# =========================
# --- CAMERA SETUP ---
# Option 1: Default webcam
# video_source = 0

# Option 2: DroidCam Virtual Camera (if DroidCam Client is installed on your PC)
# Or 2, depending on your device indices

# Option 3: DroidCam Mobile App IP stream (no PC client needed)
# Replace with the "Browser IP Cam Access" URL shown in your mobile app
video_source = 1 # We'll start scanning from index 1

if isinstance(video_source, int):
    if video_source == 0:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
    else:
        print("Scanning for DroidCam Virtual Camera...")
        cap = None
        # Windows often assigns virtual cameras to 1, 2, or 3
        for i in range(1, 4):
            temp_cap = cv2.VideoCapture(i)
            if temp_cap.isOpened():
                print(f"Successfully connected to Virtual Camera at index {i}")
                cap = temp_cap
                break
            temp_cap.release()
            
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(video_source) # Fallback to trigger normal error
else:
    # Network streams (Option 3) don't need DSHOW
    cap = cv2.VideoCapture(video_source)

if not cap.isOpened():
    print(f"Error: Could not open video device or stream from source: {video_source}")
    exit(1)


face_tracker = FaceTracker()
sleep_detector = SleepDetector()
attention_detector = AttentionDetector()
mobile_detector = MobileDetector()
writing_detector = WritingDetector()
logger = ViolationLogger()
notifier = WhatsAppNotifier()

print("=== Classroom Monitoring Started ===")

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = face_tracker.detect_faces(frame)

    # Run mobile and writing detection ONCE per frame
    mobile_present = mobile_detector.detect(frame)
    writing_present = writing_detector.detect(frame)

    # Handle missing face for attention
    if len(faces) == 0:
        attentive = attention_detector.detect(None)
        if not attentive:
            cv2.putText(frame, "NOT ATTENTIVE",
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,0,255), 2)
            if logger.allowed("attention"):
                image_path = logger.save(frame, (0,0,frame.shape[1],frame.shape[0]), "not_attentive")
                notifier.send("Not attentive - Face Missing", image_path)

    for (x, y, w, h) in faces:
        # Draw face box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        print(f"Face detected at {x},{y} w:{w} h:{h}")

        face_roi = frame[y:y+h, x:x+w]
        if face_roi.size == 0:
            print("Face ROI size is 0")
            continue
        cv2.imshow("FACE ROI", face_roi)

        # -------------------------
        # SLEEP DETECTION
        # -------------------------
        sleeping = sleep_detector.detect(face_roi)
        print(f"Motion Level: {getattr(sleep_detector, 'last_motion_level', 'N/A')}")
        print(f"Sleep status: {sleeping} (Frames closed: {sleep_detector.closed_frames})")
        if sleeping:
            cv2.putText(frame, "SLEEPING",
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,0,255), 2)

            if logger.allowed("sleeping"):
                image_path = logger.save(frame, (x,y,w,h), "sleeping")
                notifier.send("Sleeping detected", image_path)

        # -------------------------
        # ATTENTION DETECTION
        # -------------------------
        attentive = attention_detector.detect(face_roi)
        print(f"Attention status: {attentive}")
        if not attentive:
            cv2.putText(frame, "NOT ATTENTIVE",
                        (x, y-30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,0,255), 2)

            if logger.allowed("attention"):
                image_path = logger.save(frame, (x,y,w,h), "not_attentive")
                notifier.send("Not attentive", image_path)

        # -------------------------
        # MOBILE DETECTION
        # -------------------------
        if mobile_present:
            cv2.putText(frame, "MOBILE DETECTED",
                        (x, y-50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,0,255), 2)

            if logger.allowed("mobile"):
                image_path = logger.save(frame, (x,y,w,h), "mobile")
                notifier.send("Mobile usage detected", image_path)

        # -------------------------
        # WRITING DETECTION
        # -------------------------
        if writing_present:
            cv2.putText(frame, "WRITING DETECTED",
                        (x, y-70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255,165,0), 2)  # Orange color for writing

            if logger.allowed("writing"):
                image_path = logger.save(frame, (x,y,w,h), "writing")
                # notifier.send("Writing detected", image_path) # Optional: uncomment to send whatsapp alert for writing

    # Display frame
    cv2.imshow("AI Classroom Monitoring System", frame)

    # Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# CLEANUP
# =========================
cap.release()
cv2.destroyAllWindows()
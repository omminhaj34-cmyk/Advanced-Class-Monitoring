import cv2

try:
    import mediapipe as mp
    HAS_MP = True
    mp_face_detection = mp.solutions.face_detection
except (ImportError, AttributeError):
    HAS_MP = False

class FaceTracker:
    def __init__(self):
        if HAS_MP:
            self.face_detection = mp_face_detection.FaceDetection(
                min_detection_confidence=0.6,
                model_selection=0 # 0 is ideal for faces within 2 meters
            )
            print("FaceTracker initialized with MediaPipe.")
        else:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            print("WARNING: MediaPipe not found. FaceTracker initialized with Haar Cascades.")

    def detect_faces(self, frame):
        faces = []
        if HAS_MP:
            # MediaPipe operates best on RGB images
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_detection.process(rgb_frame)
            
            if results.detections:
                h, w, _ = frame.shape
                for detection in results.detections:
                    bboxC = detection.location_data.relative_bounding_box
                    
                    # Convert normalized coords to pixel coords
                    x = int(bboxC.xmin * w)
                    y = int(bboxC.ymin * h)
                    box_w = int(bboxC.width * w)
                    box_h = int(bboxC.height * h)
                    
                    # Ensure bounding box is within frame boundaries
                    x = max(0, x)
                    y = max(0, y)
                    box_w = min(w - x, box_w)
                    box_h = min(h - y, box_h)
                    
                    # Prevent zero-size boxes
                    if box_w > 0 and box_h > 0:
                        faces.append((x, y, box_w, box_h))
        else:
            # Haar Cascade fallback
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces_raw = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(40, 40)
            )
            for (x, y, w, h) in faces_raw:
                faces.append((x, y, w, h))
                
        return faces
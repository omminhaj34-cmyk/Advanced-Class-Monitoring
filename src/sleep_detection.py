import cv2
import numpy as np
import math

try:
    import mediapipe as mp
    import mediapipe.python.solutions.face_mesh as mp_face_mesh
    HAS_MP = True
except (ImportError, AttributeError):
    HAS_MP = False

class SleepDetector:
    def __init__(self, fps=None, threshold_seconds=1.5, debug=False):
        self.closed_frames = 0
        self.threshold_frames = int(fps * threshold_seconds) if fps else 15
        self.debug = debug
        
        self.ear_threshold = 0.19 # EAR below this means eyes are closed

        if HAS_MP:
            self.mp_face_mesh = mp_face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            # Landmark indices for eyes
            self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
            self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]
            print("SleepDetector initialized with MediaPipe FaceMesh (EAR method).")
        else:
            self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")
            print("WARNING: MediaPipe not found. SleepDetector initialized with Haar Cascades fallback.")
            print("For much higher accuracy, run: pip install mediapipe")

    def _euclidean_distance(self, p1, p2):
        return math.dist([p1.x, p1.y], [p2.x, p2.y])

    def _calculate_ear(self, landmarks, eye_indices):
        # EAR formula: (vertical1 + vertical2) / (2 * horizontal)
        p2_p6 = self._euclidean_distance(landmarks[eye_indices[1]], landmarks[eye_indices[5]])
        p3_p5 = self._euclidean_distance(landmarks[eye_indices[2]], landmarks[eye_indices[4]])
        p1_p4 = self._euclidean_distance(landmarks[eye_indices[0]], landmarks[eye_indices[3]])
        
        # Prevent division by zero
        if p1_p4 == 0:
            return 0.0
            
        ear = (p2_p6 + p3_p5) / (2.0 * p1_p4)
        return ear

    def detect(self, face_roi):
        # Default assumption: eyes open
        is_sleeping_frame = False

        if HAS_MP:
            # MediaPipe operates best on RGB images
            rgb_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_roi)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                left_ear = self._calculate_ear(landmarks, self.LEFT_EYE)
                right_ear = self._calculate_ear(landmarks, self.RIGHT_EYE)
                ear = (left_ear + right_ear) / 2.0
                
                if self.debug:
                    print(f"EAR: {ear:.3f}")

                if ear < self.ear_threshold:
                    is_sleeping_frame = True
            else:
                # If face mesh fails to detect landmarks inside the ROI, 
                # we don't automatically assume sleep. 
                pass 
        else:
            # Haar Cascade fallback
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            # Look in upper half of face only to avoid mouth
            h, w = gray.shape
            upper_face = gray[0:max(1, int(h/2)), :] 
            
            eyes = self.eye_cascade.detectMultiScale(upper_face, scaleFactor=1.1, minNeighbors=3)
            # If no eyes detected in upper half, assume closed
            if len(eyes) == 0:
                is_sleeping_frame = True
        
        if is_sleeping_frame:
            self.closed_frames += 1
        else:
            # Decrement score so isolated blinks don't trigger sleep
            self.closed_frames -= 2
            
        if self.closed_frames < 0:
            self.closed_frames = 0

        # Optional Debug print
        if self.debug:
            print(f"Sleep logic: Score={self.closed_frames}/{self.threshold_frames}")

        return self.closed_frames >= self.threshold_frames

class AttentionDetector:
    def __init__(self):
        self.inattentive_frames = 0
        self.threshold = 100  # Approximating 5 seconds based on webcam framerates (~20 FPS)

    def detect(self, face_roi):
        # A missing face means the student completely turned away or slumped down
        if face_roi is None:
            self.inattentive_frames += 1
        else:
            h, w, _ = face_roi.shape
            ratio = w / h

            # Frontal faces have fairly stable ratio (~ 0.75 to 1.4)
            # If outside this range, the head is likely turned
            if ratio < 0.75 or ratio > 1.4:
                self.inattentive_frames += 1
            else:
                self.inattentive_frames -= 2  # Recover quickly if they look back
                if self.inattentive_frames < 0:
                    self.inattentive_frames = 0

        # Return False (not attentive) ONLY if threshold is exceeded
        if self.inattentive_frames >= self.threshold:
            return False
            
        return True
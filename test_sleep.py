import cv2
import numpy as np
from src.sleep_detection import SleepDetector

# Create dummy frame sequence
sd = SleepDetector(debug=True)

print("Starting fake camera feed with NO motion...")
# Feed the exact same image 25 times to trigger sleep
frame = np.ones((400, 400, 3), dtype=np.uint8) * 128
for i in range(25):
    res = sd.detect(frame)
    if res:
        print(f"Frame {i}: SLEEP TRIGGERED!")

print("\nStarting fake camera feed WITH motion...")
# Feed random noise frames to wake up
for i in range(10):
    frame = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
    res = sd.detect(frame)
    if not res:
        print(f"Frame {i}: WOKEN UP!")

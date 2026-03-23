# Smart Classroom Monitoring System

An AI-based classroom monitoring system using YOLOv8 and MediaPipe to detect student behaviour automatically.

## Features
- Mobile phone detection using YOLOv8
- Sleep detection using facial landmarks
- Attention monitoring using head pose estimation
- Writing detection using pose tracking
- Violation logging system

## Project Structure

src/
 main.py                # Main execution pipeline
 face_tracker.py        # Face detection and tracking
 mobile_detection.py    # YOLO mobile detection
 sleep_detection.py     # Eye aspect ratio sleep detection
 attention.py           # Head pose estimation
 writing_detection.py   # Pose based writing detection
 violation.py           # Violation logging
 notifier.py            # Alerts and notifications

## Technologies Used

Python  
OpenCV  
YOLOv8  
MediaPipe  
NumPy  

## How to Run

Install dependencies:

pip install -r requirements.txt

Run project:

python src/main.py

## Future Improvements

- Web dashboard
- Real time alerts
- Cloud deployment
- Database logging
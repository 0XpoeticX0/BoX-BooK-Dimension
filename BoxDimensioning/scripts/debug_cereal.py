import cv2
import numpy as np

cap = cv2.VideoCapture("BoxDimensioning/data/benchmark_20/videos/cereal_box_sweep_01.mp4")
ret, frame = cap.read()
cap.release()

if ret:
    h, w = frame.shape[:2]
    print(f"Frame shape: {w}x{h}")
    # Downscale for analysis
    small = cv2.resize(frame, (720, 960))
    # Check color distribution or edges
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # Save a thumbnail
    cv2.imwrite("BoxDimensioning/outputs/cereal_frame_01.jpg", small)
    print("Saved sample frame to BoxDimensioning/outputs/cereal_frame_01.jpg")

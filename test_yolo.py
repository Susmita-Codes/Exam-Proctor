from ultralytics import YOLO
import cv2
import numpy as np

print("Loading model...")
model = YOLO("yolov8n.pt")
print("Model loaded.")

# Dummy image
img = np.zeros((320, 320, 3), dtype=np.uint8)
print("Running inference...")
results = model(img, verbose=False)
print("Inference successful. Found {} boxes.".format(len(results[0].boxes)))

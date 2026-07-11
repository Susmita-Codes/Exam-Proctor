import dlib
import numpy as np

_predictor = None

def get_landmark_model(saved_model=None):
    global _predictor
    if _predictor is None:
        _predictor = dlib.shape_predictor("gaze_tracking/trained_models/shape_predictor_68_face_landmarks.dat")
    return _predictor

def detect_marks(img, model, face):
    # face is a list/tuple/array [left, top, right, bottom]
    rect = dlib.rectangle(left=int(face[0]), top=int(face[1]), right=int(face[2]), bottom=int(face[3]))
    shape = model(img, rect)
    
    marks = np.empty((68, 2), dtype=np.uint32)
    for i in range(68):
        marks[i] = [shape.part(i).x, shape.part(i).y]
        
    return marks
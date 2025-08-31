import cv2
from deepface import DeepFace

def extract_face_features_from_frame(frame):
    try:
        analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        dominant_emotion = analysis[0]['dominant_emotion']
        return dominant_emotion
    except Exception:
        return 'neutral'
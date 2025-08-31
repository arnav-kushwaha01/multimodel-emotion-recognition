import numpy as np
from tensorflow.keras.models import load_model

from preprocessing.preprocess_audio import extract_audio_features
from preprocessing.preprocess_text import extract_text_emotion
from preprocessing.preprocess_video import extract_face_features_from_frame
from utils.emotion_labels import get_emotion_label
import cv2

from config import AUDIO_MODEL_PATH, VIDEO_MODEL_PATH, TEXT_MODEL_PATH, FUSION_MODEL_PATH

def predict_emotion(audio_path, video_path, text_input):
    # Load models
    audio_model = load_model(AUDIO_MODEL_PATH)
    video_model = load_model(VIDEO_MODEL_PATH)
    text_model = load_model(TEXT_MODEL_PATH)
    fusion_model = load_model(FUSION_MODEL_PATH)

    # Extract features
    audio_features = extract_audio_features(audio_path)
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    video_emotion = extract_face_features_from_frame(frame)
    text_emotion = extract_text_emotion(text_input)

    # Convert emotions to one-hot
    def emotion_to_vector(label):
        mapping = ['angry', 'happy', 'neutral', 'sad', 'surprised']
        vector = [0] * 5
        if label in mapping:
            vector[mapping.index(label)] = 1
        return vector

    audio_pred = audio_model.predict(np.array([audio_features]))[0]
    video_pred = np.array([emotion_to_vector(video_emotion)])
    text_pred = np.array([emotion_to_vector(text_emotion)])

    # Concatenate and fuse
    fusion_input = np.concatenate((audio_pred, video_pred[0], text_pred[0]))
    final_pred = fusion_model.predict(np.array([fusion_input]))
    return get_emotion_label(np.argmax(final_pred))
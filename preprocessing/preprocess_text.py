import torch
from transformers import pipeline

emotion_classifier = pipeline("sentiment-analysis")

def extract_text_emotion(text):
    result = emotion_classifier(text)
    return result[0]['label'].lower()
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
from inference.predict import predict_emotion
from moviepy.editor import VideoFileClip
import whisper

st.title("Multimodal Emotion Recognition (Video only)")

video_file = st.file_uploader("Upload Video", type=['mp4', 'avi'])

if st.button("Predict Emotion"):
    if video_file:
        # Save video
        video_path = "temp_video.mp4"
        with open(video_path, "wb") as f:
            f.write(video_file.read())

        # Extract audio
        st.info("Extracting audio from video...")
        video = VideoFileClip(video_path)
        audio_path = "temp_audio.wav"
        video.audio.write_audiofile(audio_path)

        # Transcribe audio
        st.info("Transcribing speech to text...")
        model = whisper.load_model("base")
        result = model.transcribe(audio_path)
        transcript = result["text"]

        st.success(f"Transcript: {transcript}")

        # Predict emotion
        st.info("Predicting emotion...")
        prediction = predict_emotion(audio_path, video_path, transcript)
        st.success(f"Predicted Emotion: {prediction}")
    else:
        st.error("Please upload a video file.")

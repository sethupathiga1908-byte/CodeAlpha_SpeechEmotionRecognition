
from pathlib import Path

import numpy as np
import soundfile as sf
import streamlit as st
import torch
import torch.nn as nn
from python_speech_features import mfcc, delta

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered"
)

EMOTIONS = [
    "neutral", "calm", "happy", "sad",
    "angry", "fearful", "disgust", "surprised"
]

MODEL_PATH = Path("models/speech_emotion_model.pth")
DATA_PATH = Path("data/processed/train_test_data.npz")


class EmotionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(240, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 8)
        )

    def forward(self, x):
        return self.network(x)


def extract_audio_features(uploaded_file):
    audio, sr = sf.read(uploaded_file)

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    if len(audio) == 0:
        raise ValueError("The audio file is empty.")

    if sr != 22050:
        old_time = np.arange(len(audio)) / sr
        new_length = int(len(audio) * 22050 / sr)
        new_time = np.arange(new_length) / 22050
        audio = np.interp(new_time, old_time, audio)
        sr = 22050

    audio = audio[:sr * 4]

    if len(audio) < int(sr * 0.3):
        raise ValueError("Audio is too short. Upload at least 0.3 seconds.")

    static = mfcc(
        audio,
        samplerate=sr,
        numcep=40,
        nfilt=40,
        nfft=1024
    )

    delta_1 = delta(static, 2)
    delta_2 = delta(delta_1, 2)

    feature_parts = []

    for matrix in [static, delta_1, delta_2]:
        feature_parts.extend([
            np.mean(matrix, axis=0),
            np.std(matrix, axis=0)
        ])

    return np.concatenate(feature_parts).astype(np.float32)


@st.cache_resource
def load_model():
    data = np.load(DATA_PATH)
    mean = data["mean"]
    std = data["std"]

    model = EmotionNet()
    state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
    model.load_state_dict(state)
    model.eval()

    return model, mean, std


st.title("🎙️ Speech Emotion Recognition")
st.write(
    "Upload a speech audio file to predict the emotion "
    "using a deep learning model."
)

if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error("Model or preprocessing data is missing.")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload WAV audio",
    type=["wav"]
)

if uploaded_file is not None:
    st.audio(uploaded_file, format="audio/wav")

    if st.button("Predict Emotion", type="primary"):
        try:
            with st.spinner("Analysing speech..."):
                model, mean, std = load_model()

                features = extract_audio_features(uploaded_file)
                features = (features - mean) / std

                tensor = torch.tensor(
                    features,
                    dtype=torch.float32
                ).unsqueeze(0)

                with torch.no_grad():
                    logits = model(tensor)
                    scores = torch.softmax(logits, dim=1)[0]

                predicted_id = int(torch.argmax(scores).item())
                predicted_emotion = EMOTIONS[predicted_id]

            st.success("Prediction completed!")

            st.subheader("Predicted Emotion")
            st.title(predicted_emotion.capitalize())

            st.subheader("Emotion Scores")

            for emotion, score in zip(EMOTIONS, scores.tolist()):
                st.write(f"{emotion.capitalize()}: {score * 100:.2f}%")
                st.progress(float(score))

            st.caption(
                "Scores are model outputs, not calibrated probabilities. "
                "Predictions may be incorrect, especially for unfamiliar voices."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")

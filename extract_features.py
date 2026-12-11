
from pathlib import Path
import numpy as np
import soundfile as sf
from python_speech_features import mfcc, delta

DATA_DIR = Path("data")
OUTPUT_DIR = DATA_DIR / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

emotion_to_id = {
    emotion: index
    for index, emotion in enumerate(EMOTIONS.values())
}

features, labels, actors = [], [], []
audio_files = sorted(DATA_DIR.rglob("*.wav"))

for index, file in enumerate(audio_files, start=1):
    parts = file.stem.split("-")
    emotion = EMOTIONS[parts[2]]
    actor_id = int(parts[6])

    try:
        audio, sr = sf.read(file)

        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)

        if sr != 22050:
            old_time = np.arange(len(audio)) / sr
            new_length = int(len(audio) * 22050 / sr)
            new_time = np.arange(new_length) / 22050
            audio = np.interp(new_time, old_time, audio)
            sr = 22050

        audio = audio[:sr * 4]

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

        feature = np.concatenate(feature_parts)

        features.append(feature)
        labels.append(emotion_to_id[emotion])
        actors.append(actor_id)

    except Exception as error:
        print("Error:", file.name, error)

    if index % 100 == 0:
        print(f"Processed {index}/{len(audio_files)}")

X = np.array(features, dtype=np.float32)
y = np.array(labels, dtype=np.int64)
actor_ids = np.array(actors, dtype=np.int64)

np.savez_compressed(
    OUTPUT_DIR / "ravdess_features.npz",
    X=X,
    y=y,
    actors=actor_ids
)

print("\nImproved feature extraction completed!")
print("Feature shape:", X.shape)
print("Total processed:", len(X))



from pathlib import Path
from collections import Counter

DATA_DIR = Path("data")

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

audio_files = list(DATA_DIR.rglob("*.wav"))

emotion_counts = Counter()
invalid_files = []

for file in audio_files:
    parts = file.stem.split("-")

    if len(parts) != 7:
        invalid_files.append(file.name)
        continue

    emotion_code = parts[2]

    if emotion_code in EMOTIONS:
        emotion_counts[EMOTIONS[emotion_code]] += 1
    else:
        invalid_files.append(file.name)

print("Total audio files:", len(audio_files))
print("\nEmotion distribution:")

for emotion, count in sorted(emotion_counts.items()):
    print(f"{emotion}: {count}")

print("\nValid audio files:", sum(emotion_counts.values()))
print("Invalid files:", len(invalid_files))

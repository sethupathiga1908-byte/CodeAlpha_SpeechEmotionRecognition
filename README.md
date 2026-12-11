
# Speech Emotion Recognition

## Project Overview
Speech Emotion Recognition is a deep learning project that identifies emotions from speech audio recordings.

The system extracts MFCC, Delta and Delta-Delta audio features and uses a PyTorch neural network to classify speech into eight emotion categories.

## Technologies Used
- Python
- PyTorch
- NumPy
- SoundFile
- Python Speech Features
- Streamlit

## Dataset
RAVDESS Speech Audio Dataset

- 1,440 audio recordings
- 24 actors
- 8 emotion categories

Dataset source:
https://zenodo.org/records/1188976

Dataset license: CC BY-NC-SA 4.0.
The dataset is not included in this repository. Download it separately and place the extracted actor folders inside the `data` directory.

## Supported Emotions
1. Neutral
2. Calm
3. Happy
4. Sad
5. Angry
6. Fearful
7. Disgust
8. Surprised

## Model Architecture
- Input layer: 240 features
- Fully connected layer: 128 neurons
- ReLU activation
- Batch Normalization
- Dropout
- Fully connected layer: 64 neurons
- ReLU activation
- Output layer: 8 emotion classes

## Feature Extraction
- 40 MFCC coefficients
- Delta features
- Delta-Delta features
- Mean and standard deviation statistics

Total: 240 features per audio recording.

## Dataset Split
Speaker-independent split:

- Training: Actors 01–16 (960 recordings)
- Validation: Actors 17–20 (240 recordings)
- Testing: Actors 21–24 (240 recordings)

## Model Performance

Test Accuracy: 42.50%

| Metric | Score |
|---|---:|
| Accuracy | 42.50% |
| Macro Precision | 40.71% |
| Macro Recall | 42.19% |
| Macro F1 Score | 40.84% |

Note: Performance is limited. Predictions may be incorrect, particularly for certain emotions and unfamiliar speakers. Scores displayed by the application are model outputs, not calibrated probabilities.

## Application Features
- Upload WAV audio files
- Extract speech features
- Predict one of eight emotions
- Display emotion scores
- Simple Streamlit interface

## How to Run

1. Clone or download this repository.
2. Download the RAVDESS Speech Audio dataset.
3. Extract the actor folders into the `data` directory.
4. Install dependencies:

   pip install -r requirements.txt

5. Prepare and extract features:

   python prepare_dataset.py
   python extract_features.py
   python split_dataset.py

6. Train the model:

   python train_model.py

7. Evaluate:

   python evaluate_model.py

8. Launch the application:

   python -m streamlit run app.py

## Project Structure

CodeAlpha_SpeechEmotionRecognition/
- app.py
- prepare_dataset.py
- extract_features.py
- split_dataset.py
- train_model.py
- evaluate_model.py
- requirements.txt
- README.md
- data/
- models/

## Disclaimer
This project is developed for educational purposes. Speech emotion predictions are not guaranteed to represent a person's actual emotional state.

## Author
Sethupathi

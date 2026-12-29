# # Emotion Classifier

A machine learning web application that predicts the underlying emotion of a text input across six classes (**Sadness**, **Anger**, **Love**, **Surprise**, **Fear**, and **Joy**) along with a confidence score.

**Live Demo:** [emotionclassifier-app.streamlit.app](https://emotionclassifier-app.streamlit.app/)

---

## Features

- Real-time emotion classification from any English sentence or paragraph
- Displays predicted emotion and model confidence percentage
- Automated text preprocessing (lowercasing, non-ASCII/emoji removal, digit and punctuation stripping)
- Lightweight, fast inference powered by a serialized `scikit-learn` pipeline

---

## Model & Performance

| Component | Details |
| :--- | :--- |
| **Algorithm** | Logistic Regression |
| **Feature Extraction** | Bag of Words (`CountVectorizer`) |
| **Classes** | Sadness, Anger, Love, Surprise, Fear, Joy |
| **Dataset Size** | 16,000 labeled text samples (12,800 train / 3,200 test) |
| **Accuracy** | **86.28%** |

---

## Tech Stack

- **Language:** Python
- **Web Framework:** Streamlit
- **Machine Learning:** scikit-learn
- **Model Serialization:** joblib

---

## Project Structure

```text
emotion_classifier_app/
├── emotion_prediction.py   # Streamlit web application
├── emotion_model.pkl       # Trained Logistic Regression model
├── vectorizer.pkl          # Fitted CountVectorizer
├── requirements.txt        # Python dependencies
└── README.md

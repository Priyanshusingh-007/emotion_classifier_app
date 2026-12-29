import string
import joblib
import streamlit as st

# Load saved model and vectorizer
model = joblib.load('emotion_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# Replace these labels with the exact mapping from your notebook
EMOTION_MAP = {
    0: 'sadness',
    1: 'anger',
    2: 'love',
    3: 'surprise',
    4: 'fear',
    5: 'joy',
}

def clean_text(txt):
    txt = txt.lower()
    txt = ''.join(ch for ch in txt if ch.isascii())
    txt = ''.join(ch for ch in txt if not ch.isdigit())
    txt = txt.translate(str.maketrans('', '', string.punctuation))
    return txt.strip()

st.title("Emotion Classifier")
st.write("Enter a sentence below to predict the emotion.")

user_input = st.text_area("Your text:", placeholder="e.g., I feel so grateful and happy today!")

if st.button("Predict Emotion"):
    if not user_input.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(user_input)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        emotion = EMOTION_MAP.get(pred, str(pred))

        st.success(f"Predicted Emotion: **{emotion.capitalize()}**")

        # Optional: show confidence score
        if hasattr(model, "predict_proba"):
            confidence = model.predict_proba(vec).max() * 100
            st.caption(f"Confidence: {confidence:.1f}%")
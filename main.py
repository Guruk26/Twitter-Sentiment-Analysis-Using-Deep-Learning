# Streamlit is used to create the interactive web interface.
import streamlit as st

# TensorFlow/Keras loads the saved neural network and prepares padded sequences.
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Pickle restores the tokenizer object that was fitted during model training.
import pickle

# NumPy is used to identify the sentiment class with the highest probability.
import numpy as np

# Path keeps file access independent of the terminal's current working directory.
from pathlib import Path

# Resolve artifacts relative to this script so the app works from any launch directory.
BASE_DIR = Path(__file__).resolve().parent

# This matches the 99-token sequence length used while training the model.
MAX_SEQUENCE_LENGTH = 99


# Cache these resources so Streamlit loads the model and tokenizer once per session,
# rather than reading large files again every time the user changes the interface.
@st.cache_resource
def load_assets():
    model = load_model(BASE_DIR / "model.h5", compile=False)
    with (BASE_DIR / "tokenizer.plk").open("rb") as file:
        tokenizer = pickle.load(file)
    return model, tokenizer


# Stop the app with a clear message if a trained artifact is missing or incompatible.
try:
    model, tokenizer = load_assets()
except Exception as exc:
    st.error(f"Could not load the trained model or tokenizer: {exc}")
    st.stop()

# Display the application title and instructions above the text input.
st.title("Twitter Tweets Sentiment Analysis")
st.write("Enter a tweet to classify its sentiment.")

# Capture the text that the user wants to classify.
tweet = st.text_area("Tweet")

# Prediction is performed only after the user presses the button.
if st.button("Predict Sentiment"):
    # Empty text cannot provide useful input to the trained model.
    if not tweet.strip():
        st.warning("Please enter a tweet before predicting.")
    else:
        # Convert words into the integer IDs learned by the saved tokenizer.
        sequences = tokenizer.texts_to_sequences([tweet])

        # Pad or trim the sequence to exactly 99 tokens.
        # "pre" padding preserves the end of a tweet by adding padding at the beginning.
        sequences = pad_sequences(
            sequences,
            padding="pre",
            truncating="pre",
            maxlen=MAX_SEQUENCE_LENGTH,
        )

        # The model returns a probability for each of the three sentiment classes.
        prediction = model.predict(sequences, verbose=0)

        # Select the class with the largest probability and display its confidence.
        predicted_class = int(np.argmax(prediction, axis=1)[0])
        confidence = float(np.max(prediction))

        # Training assigned numeric labels 0, 1, and 2 to Negative, Neutral, and Positive.
        sentiment_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
        st.success(
            f"Sentiment: **{sentiment_map[predicted_class]}** "
            f"(confidence: {confidence:.2%})"
        )

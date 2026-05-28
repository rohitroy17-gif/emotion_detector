
import streamlit as st
import joblib
import pandas as pd
import string
import nltk
from nltk.corpus import stopwords

# Download NLTK data (if not already downloaded)
try:
    nltk.data.find('corpora/stopwords')
except Exception: # Changed from nltk.downloader.DownloadError to Exception
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except Exception: # Changed from nltk.downloader.DownloadError to Exception
    nltk.download('punkt')

stop_words = set(stopwords.words('english'))

# Define preprocessing functions
def remove_punc(text):
    return text.translate(str.maketrans('', '', string.punctuation))

def remove_num(text):
    new_text = ""
    for char in text:
        if not char.isdigit():
            new_text += char
    return new_text

def remove_stopwords_func(text):
    words = text.split()
    cleaned_words = [word for word in words if word not in stop_words]
    return " ".join(cleaned_words)

def preprocess_text(text):
    text = text.lower()
    text = remove_punc(text)
    text = remove_num(text)
    text = remove_stopwords_func(text)
    return text

# Load the trained model and vectorizer
# Make sure these files ('logistic_regression_model.pkl', 'bow_vectorizer.pkl') are in the same directory as your app.py
try:
    lr_model = joblib.load('logistic_regression_model.pkl')
    bow_vectorizer = joblib.load('bow_vectorizer.pkl')
    st.success("Model and vectorizer loaded successfully!")
except FileNotFoundError:
    st.error("Error: Model or vectorizer files not found. Please ensure 'logistic_regression_model.pkl' and 'bow_vectorizer.pkl' are in the same directory.")
    st.stop()

# Map emotion numbers back to names
emotion_numbers_map = {
    0: 'fun', 1: 'surprise', 2: 'neutral', 3: 'enthusiasm', 4: 'happiness',
    5: 'hate', 6: 'sadness', 7: 'empty', 8: 'love', 9: 'relief', 10: 'anger'
}

# Streamlit App
st.title('Emotion Prediction App')
st.write('Enter a sentence below to predict its emotion.')

user_input = st.text_area('Enter your text here:')

if st.button('Predict Emotion'):
    if user_input:
        # Preprocess the input text
        processed_input = preprocess_text(user_input)

        # Vectorize the preprocessed text
        input_vectorized = bow_vectorizer.transform([processed_input])

        # Make prediction
        prediction = lr_model.predict(input_vectorized)
        predicted_emotion_number = prediction[0]
        predicted_emotion_name = emotion_numbers_map.get(predicted_emotion_number, 'Unknown')

        st.success(f'The predicted emotion is: **{predicted_emotion_name}**')
    else:
        st.warning('Please enter some text to predict.')
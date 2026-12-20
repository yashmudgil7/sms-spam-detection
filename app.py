import pickle
import re
import string
from pathlib import Path

import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

BASE_DIR = Path(__file__).parent

for package in ("stopwords", "punkt", "punkt_tab"):
    nltk.download(package, quiet=True)

port_stemmer = PorterStemmer()


@st.cache_resource
def load_model():
    with open(BASE_DIR / "vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open(BASE_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)
    return tfidf, model


tfidf, model = load_model()


# Same preprocessing used during training (see sms_spam_detection.ipynb)
def clean_text(text):
    text = word_tokenize(text)  # Create tokens
    text = " ".join(text)  # Join tokens
    text = [char for char in text if char not in string.punctuation]  # Remove punctuations
    text = "".join(text)  # Join the letters
    text = [char for char in text if char not in re.findall(r"[0-9]", text)]  # Remove numbers
    text = "".join(text)  # Join the letters
    text = [word.lower() for word in text.split() if word.lower() not in set(stopwords.words("english"))]  # Remove common English words (I, you, we, ...)
    text = " ".join(text)  # Join the letters
    text = list(map(lambda x: port_stemmer.stem(x), text.split()))  # Stemming
    return " ".join(text)


st.set_page_config(page_title="SMS Spam Classifier", page_icon="📩")
st.title("SMS Spam Classifier")
st.write("Enter an SMS message and the model will predict whether it is spam or not.")

input_sms = st.text_input("Enter the Message")

if st.button("Predict"):
    if input_sms == "":
        st.header("Please Enter Your Message !!!")
    else:
        # 1. Preprocess
        transform_text = clean_text(input_sms)

        # 2. Vectorize
        vector_input = tfidf.transform([transform_text])

        # 3. Prediction
        result = model.predict(vector_input)[0]
        confidence = model.predict_proba(vector_input)[0][result] * 100

        # 4. Display
        if result == 1:
            st.header("Spam")
        else:
            st.header("Not Spam")
        st.write(f"Confidence: {confidence:.1f}%")

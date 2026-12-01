

import streamlit as st
import joblib
import re
import string
from nltk.stem import PorterStemmer

# Load saved model files
model = joblib.load("naive_bayes_model.pkl")
cv = joblib.load("count_vectorizer.pkl")
config = joblib.load("preprocessing_config.pkl")

# Load preprocessing settings
stop_words = set(config["stop_words"])
stemmer = PorterStemmer()


# Text preprocessing function
def preprocess_review(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove special characters
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Remove stopwords
    text = " ".join(
        word for word in text.split()
        if word not in stop_words
    )

    # Apply Porter Stemming
    text = " ".join(
        stemmer.stem(word) for word in text.split()
    )

    return text


# Streamlit application
st.title("Restaurant Review Sentiment Analysis")

st.write(
    "Enter a restaurant review to predict its sentiment."
)

# User input
review = st.text_area("Enter your restaurant review:")

# Prediction
if st.button("Predict Sentiment"):

    if review.strip():

        cleaned_review = preprocess_review(review)

        # Convert text into numerical features
        review_vector = cv.transform([cleaned_review])

        # Predict sentiment using the ML model
        prediction = model.predict(review_vector)[0]

        # Get prediction probabilities
        probabilities = model.predict_proba(review_vector)[0]

        # Temporary rule-based correction
        negative_patterns = [
            r"\bnever\s+(visit|go|return)\b",
            r"\bnever\s+come\s+back\b",
            r"\bnever\s+coming\s+back\b",
            r"\bwill\s+not\s+(visit|go|return)\b",
            r"\bwon't\s+(visit|go|return)\b"
        ]

        review_lower = review.lower()

        rule_override = any(
            re.search(pattern, review_lower)
            for pattern in negative_patterns
        )

        if rule_override:
            prediction = 0
            st.error("Predicted Sentiment: Negative")
            st.caption(
                "Negative sentiment identified using a rule-based correction."
            )

        else:
            if prediction == 1:
                st.success("Predicted Sentiment: Positive")
            else:
                st.error("Predicted Sentiment: Negative")

            st.write(
                f"Model Prediction Probability: "
                f"{probabilities[prediction] * 100:.2f}%"
            )

    else:
        st.warning("Please enter a review.")


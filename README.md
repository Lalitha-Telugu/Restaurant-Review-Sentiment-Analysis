# Restaurant Review Sentiment Analysis Using Naive Bayes

## Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning to classify restaurant reviews into two sentiment categories: **Positive** and **Negative**.

The main objective is to analyze customer opinions and predict whether a restaurant review expresses a positive or negative experience.

Three Naive Bayes models are implemented and compared to identify the best-performing model.


## 🚀 Live Demo

Try the Restaurant Review Sentiment Analysis application:

[Click here to open the Streamlit App](PASTE_YOUR_STREAMLIT_URL_HERE)


## Dataset Description

- Total reviews: 1,000
- Duplicate records removed: 4
- Final dataset size: 996 reviews
- Features:
  - `Review`: Restaurant customer review.
  - `Liked`: Sentiment label (0 = Negative, 1 = Positive).
- Missing values: None

## Project Workflow

1. Data Loading and Understanding
2. Exploratory Data Analysis (EDA)
3. Data Cleaning and Text Preprocessing
4. Stopword Removal (preserving negation words)
5. Porter Stemming
6. Train-Test Split (80:20)
7. Text Vectorization
8. Naive Bayes Model Building
9. Model Evaluation
10. Model Comparison
11. Testing with New Reviews
12. Model Saving
13. Streamlit Application Development

## Text Preprocessing

The following techniques were applied:

- Lowercase conversion
- Punctuation removal
- Number removal
- Special character removal
- Extra whitespace removal
- Stopword removal
- Porter Stemming

Negation words such as `not`, `no`, `nor`, and `never` were preserved to retain important sentiment information.

## Feature Extraction

Text data was converted into numerical features using:

- CountVectorizer (Bag of Words)
- TF-IDF Vectorizer
- Binary word-occurrence features

## Machine Learning Algorithms

Three Naive Bayes models were implemented:

1. Multinomial Naive Bayes with CountVectorizer
2. Multinomial Naive Bayes with TF-IDF
3. Bernoulli Naive Bayes with Binary Features

## Model Evaluation

The models were evaluated using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| MultinomialNB + CountVectorizer | **81.50%** | 80.58% | 83.00% | **81.77%** |
| MultinomialNB + TF-IDF | 80.50% | 78.50% | 84.00% | 81.16% |
| BernoulliNB + Binary Features | 79.50% | 77.06% | 84.00% | 80.38% |

### Best Model

Multinomial Naive Bayes with CountVectorizer achieved the highest test accuracy of **81.50%** and the highest F1-score of **81.77%** among the three models.

## Streamlit Application

A Streamlit application was developed to allow users to:

- Enter a restaurant review.
- Predict its sentiment.
- View the prediction probability.
- Identify the review as Positive or Negative.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## Conclusion

This project demonstrates how Natural Language Processing and Naive Bayes classification can be used to analyze restaurant customer reviews.

By comparing three Naive Bayes approaches, Multinomial Naive Bayes with CountVectorizer achieved the best overall performance on the test dataset.

The project also demonstrates how a trained machine learning model can be saved and integrated into a Streamlit application for interactive sentiment prediction.

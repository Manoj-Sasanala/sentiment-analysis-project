# Sentiment Analysis of E-Commerce User Reviews Using Machine Learning

A FastAPI-based web application that uses **Natural Language Processing (NLP)** and **Machine Learning** to classify text into **Positive, Neutral, Negative, and Irrelevant** sentiments.

## Project Overview

This project demonstrates an end-to-end sentiment analysis pipeline:

1. Negation-preserving text preprocessing
2. TF-IDF feature extraction (unigrams + bigrams, sublinear TF)
3. Logistic Regression classification (`C=10.0`)
4. Real-time sentiment prediction using FastAPI

The trained model achieved **91.61% accuracy** on the held-out test split (up from 78.82%).

## Features

- Positive, Neutral, Negative, and Irrelevant sentiment classification
- Negation-preserving text preprocessing
- TF-IDF feature extraction (1-2 n-grams)
- Logistic Regression machine learning model
- Prediction confidence score
- Interactive FastAPI web interface and JSON API (`/api/predict`, Swagger docs at `/docs`)
- Real-time sentiment analysis

## Tech Stack

- **Python**
- **FastAPI & Uvicorn**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **TF-IDF**
- **Logistic Regression**
- **HTML/CSS**

## Project Structure

```text
sentiment-analysis-project/
│
├── app.py
├── train_model.py
├── check_dataset.py
├── requirements.txt
├── model.pkl
├── vectorizer.pkl
│
├── dataset/
│   └── reviews.csv
│
├── templates/
│   └── index.html
│
├── static/
│
└── utils/
    └── preprocess.py

import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from utils.preprocess import clean_text

# Load dataset with custom column names
df = pd.read_csv(
    "dataset/reviews.csv",
    names=["id", "game", "sentiment", "review"],
)

# Keep only required columns and drop missing values
df = df[["review", "sentiment"]].dropna()

# Clean review text
df["review"] = df["review"].apply(clean_text)

# Split before vectorization to prevent train/test data leakage
X_train, X_test, y_train, y_test = train_test_split(
    df["review"],
    df["sentiment"],
    test_size=0.2,
    random_state=42,
    stratify=df["sentiment"],
)

# TF-IDF Vectorization with unigrams + bigrams and sublinear TF scaling
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=2,
    max_features=150000,
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train Logistic Regression classifier
model = LogisticRegression(C=10.0, max_iter=1000)
model.fit(X_train_vec, y_train)

# Evaluate accuracy on held-out test split
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# Save model and vectorizer
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\nModel and Vectorizer Saved Successfully.")

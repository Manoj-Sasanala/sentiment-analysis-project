import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Preserve negation words so phrases like "not good" are not inverted
NEGATION_WORDS = {
    "no",
    "not",
    "nor",
    "never",
    "neither",
    "none",
    "nothing",
    "nowhere",
    "hardly",
    "scarcely",
    "barely",
}

STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS


def clean_text(text: str) -> str:
    """Normalize text while preserving negation cues for sentiment analysis."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"[^a-z\s]", " ", text)

    words = [word for word in text.split() if word not in STOP_WORDS]
    return " ".join(words)

import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download the English stop-word list
nltk.download("stopwords", quiet=True)

# Load stop words and initialise the stemmer
STOP_WORDS = set(stopwords.words("english"))
stemmer = PorterStemmer()


def lowercase(text):
    """Convert text to lowercase."""
    return text.lower()


def tokenize(text):
    """Split text into individual words."""
    return re.findall(r"[a-z0-9]+", text.lower())


def remove_stopwords(tokens):
    """Remove common English stop words."""
    return [word for word in tokens if word not in STOP_WORDS]


def stem_tokens(tokens):
    """Reduce words to their root forms."""
    return [stemmer.stem(word) for word in tokens]


def preprocess(text, use_stemming=True):
    """
    Apply text preprocessing:
    lowercasing, tokenisation, stop-word removal,
    and optional stemming.
    """
    text = lowercase(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)

    if use_stemming:
        tokens = stem_tokens(tokens)

    return tokens


if __name__ == "__main__":
    sample = "The students are studying Information Retrieval."

    print("Without stemming:")
    print(preprocess(sample, use_stemming=False))

    print("\nWith stemming:")
    print(preprocess(sample, use_stemming=True))
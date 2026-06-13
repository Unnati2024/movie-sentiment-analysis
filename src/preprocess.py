import re
import nltk
from nltk.corpus import stopwords

# Download stopwords only once
try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))


def clean_text(text):
    """
    Cleans movie review text.

    Steps:
    1. Convert to lowercase
    2. Remove HTML tags
    3. Remove special characters and numbers
    4. Remove extra spaces
    5. Remove stopwords

    Args:
        text (str): Raw review text

    Returns:
        str: Cleaned review
    """

    if not isinstance(text, str):
        return ""

    # lowercase
    text = text.lower()

    # remove html tags
    text = re.sub(r'<.*?>', ' ', text)

    # remove non-alphabetic characters
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # remove stopwords
    words = text.split()

    filtered_words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(filtered_words)


def preprocess_review(review):
    """
    Wrapper function for prediction pipeline.

    Args:
        review (str)

    Returns:
        str
    """
    return clean_text(review)
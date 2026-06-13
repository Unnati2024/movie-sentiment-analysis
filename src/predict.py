import os
import joblib

from preprocess import preprocess_review


# ==========================
# PATHS
# ==========================

BASE_DIR = os.path.dirname(__file__)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "..",
    "models",
    "sentiment_model.pkl"
)

VECTORIZER_PATH = os.path.join(
    BASE_DIR,
    "..",
    "models",
    "tfidf_vectorizer.pkl"
)


# ==========================
# LOAD MODEL
# ==========================

model = joblib.load(MODEL_PATH)

vectorizer = joblib.load(VECTORIZER_PATH)


# ==========================
# PREDICTION FUNCTION
# ==========================

def predict_sentiment(review):
    """
    Predict sentiment of a movie review.

    Parameters:
        review (str)

    Returns:
        sentiment (str)
        confidence (float)
    """

    cleaned_review = preprocess_review(review)

    review_vector = vectorizer.transform(
        [cleaned_review]
    )

    prediction = model.predict(
        review_vector
    )[0]

    probabilities = model.predict_proba(
        review_vector
    )[0]

    confidence = max(probabilities) * 100

    sentiment = (
        "Positive"
        if prediction == 1
        else "Negative"
    )

    return sentiment, confidence

def predict_probability(review):

    cleaned_review = preprocess_review(
        review
    )

    review_vector = vectorizer.transform(
        [cleaned_review]
    )

    probabilities = model.predict_proba(
        review_vector
    )[0]

    return {
        "Negative": round(
            probabilities[0] * 100,
            2
        ),
        "Positive": round(
            probabilities[1] * 100,
            2
        )
    }

# ==========================
# COMMAND LINE TEST
# ==========================

if __name__ == "__main__":

    print("=" * 50)
    print("MOVIE REVIEW SENTIMENT ANALYZER")
    print("=" * 50)

    review = input(
        "\nEnter Movie Review:\n\n"
    )

    sentiment, confidence = predict_sentiment(
        review
    )

    print("\nPrediction :", sentiment)
    print(
        f"Confidence : {confidence:.2f}%"
    )
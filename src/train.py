import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from preprocess import clean_text


# ==========================
# LOAD DATASET
# ==========================

DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "IMDB Dataset.csv"
)

print("Loading Dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset Shape: {df.shape}")

print("\nCleaning Reviews...")

df["review"] = df["review"].apply(clean_text)

# Convert labels to numeric
df["sentiment"] = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})


# ==========================
# TRAIN TEST SPLIT
# ==========================

X = df["review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================
# TF-IDF VECTORIZATION
# ==========================

print("\nCreating TF-IDF Features...")

vectorizer = TfidfVectorizer(
    max_features=5000
)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)


# ==========================
# LOGISTIC REGRESSION
# ==========================

print("\nTraining Logistic Regression...")

lr_model = LogisticRegression(
    max_iter=1000
)

lr_model.fit(
    X_train_tfidf,
    y_train
)

lr_predictions = lr_model.predict(
    X_test_tfidf
)

lr_accuracy = accuracy_score(
    y_test,
    lr_predictions
)


# ==========================
# NAIVE BAYES
# ==========================

print("\nTraining Naive Bayes...")

nb_model = MultinomialNB()

nb_model.fit(
    X_train_tfidf,
    y_train
)

nb_predictions = nb_model.predict(
    X_test_tfidf
)

nb_accuracy = accuracy_score(
    y_test,
    nb_predictions
)


# ==========================
# RESULTS
# ==========================

print("\n" + "=" * 50)
print("MODEL COMPARISON")
print("=" * 50)

print(f"Logistic Regression Accuracy : {lr_accuracy:.4f}")
print(f"Naive Bayes Accuracy         : {nb_accuracy:.4f}")

best_model = lr_model

print("\nBest Model Selected: Logistic Regression")


# ==========================
# CLASSIFICATION REPORT
# ==========================

print("\nClassification Report")

print(
    classification_report(
        y_test,
        lr_predictions
    )
)

print("\nConfusion Matrix")

print(
    confusion_matrix(
        y_test,
        lr_predictions
    )
)


# ==========================
# TOP POSITIVE/NEGATIVE WORDS
# ==========================

print("\n" + "=" * 50)
print("TOP WORDS LEARNED BY MODEL")
print("=" * 50)

feature_names = vectorizer.get_feature_names_out()

coefficients = lr_model.coef_[0]

top_positive = coefficients.argsort()[-15:]

top_negative = coefficients.argsort()[:15]


print("\nTop Positive Words")

for index in reversed(top_positive):
    print(
        f"{feature_names[index]} "
        f"({coefficients[index]:.3f})"
    )


print("\nTop Negative Words")

for index in top_negative:
    print(
        f"{feature_names[index]} "
        f"({coefficients[index]:.3f})"
    )


# ==========================
# SAVE MODELS
# ==========================

MODEL_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "models"
)

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(
    lr_model,
    os.path.join(
        MODEL_DIR,
        "sentiment_model.pkl"
    )
)

joblib.dump(
    nb_model,
    os.path.join(
        MODEL_DIR,
        "nb_model.pkl"
    )
)

joblib.dump(
    vectorizer,
    os.path.join(
        MODEL_DIR,
        "tfidf_vectorizer.pkl"
    )
)

print("\nModels Saved Successfully!")


# ==========================
# SAVE KEYWORDS FILE
# ==========================

keywords_file = os.path.join(
    MODEL_DIR,
    "top_keywords.txt"
)

with open(
    keywords_file,
    "w",
    encoding="utf-8"
) as f:

    f.write("TOP POSITIVE WORDS\n")
    f.write("-" * 30 + "\n")

    for index in reversed(top_positive):
        f.write(
            f"{feature_names[index]} "
            f"({coefficients[index]:.3f})\n"
        )

    f.write("\n\n")

    f.write("TOP NEGATIVE WORDS\n")
    f.write("-" * 30 + "\n")

    for index in top_negative:
        f.write(
            f"{feature_names[index]} "
            f"({coefficients[index]:.3f})\n"
        )

print("Keywords Saved Successfully!")


# ==========================
# FINAL SUMMARY
# ==========================

print("\n" + "=" * 50)
print("TRAINING COMPLETED")
print("=" * 50)

print(f"Dataset Size : {len(df)}")
print(f"Training Samples : {len(X_train)}")
print(f"Testing Samples : {len(X_test)}")

print(f"\nLogistic Regression Accuracy : {lr_accuracy:.4f}")
print(f"Naive Bayes Accuracy         : {nb_accuracy:.4f}")

print("\nFiles Generated:")

print("✔ sentiment_model.pkl")
print("✔ nb_model.pkl")
print("✔ tfidf_vectorizer.pkl")
print("✔ top_keywords.txt")
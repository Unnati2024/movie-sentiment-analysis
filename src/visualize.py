import os
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from preprocess import clean_text


# ==========================
# PATHS
# ==========================

BASE_DIR = os.path.dirname(__file__)

DATA_PATH = os.path.join(
    BASE_DIR,
    "..",
    "data",
    "IMDB Dataset.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "..",
    "outputs"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================
# LOAD DATASET
# ==========================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Cleaning reviews...")

df["review"] = df["review"].apply(clean_text)


# ==========================
# POSITIVE WORD CLOUD
# ==========================

print("Generating Positive Word Cloud...")

positive_reviews = " ".join(
    df[df["sentiment"] == "positive"]["review"]
)

positive_wc = WordCloud(
    width=1200,
    height=600,
    background_color="white",
    max_words=200
).generate(positive_reviews)

plt.figure(figsize=(12, 6))

plt.imshow(
    positive_wc,
    interpolation="bilinear"
)

plt.axis("off")

plt.title(
    "Positive Review Word Cloud"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "positive_wordcloud.png"
    )
)

plt.close()


# ==========================
# NEGATIVE WORD CLOUD
# ==========================

print("Generating Negative Word Cloud...")

negative_reviews = " ".join(
    df[df["sentiment"] == "negative"]["review"]
)

negative_wc = WordCloud(
    width=1200,
    height=600,
    background_color="white",
    max_words=200
).generate(negative_reviews)

plt.figure(figsize=(12, 6))

plt.imshow(
    negative_wc,
    interpolation="bilinear"
)

plt.axis("off")

plt.title(
    "Negative Review Word Cloud"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "negative_wordcloud.png"
    )
)

plt.close()


# ==========================
# SENTIMENT DISTRIBUTION
# ==========================

print("Generating Sentiment Distribution Chart...")

sentiment_counts = df["sentiment"].value_counts()

plt.figure(figsize=(6, 5))

plt.bar(
    sentiment_counts.index,
    sentiment_counts.values
)

plt.title(
    "Sentiment Distribution"
)

plt.xlabel("Sentiment")

plt.ylabel("Number of Reviews")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "sentiment_distribution.png"
    )
)

plt.close()


# ==========================
# MODEL COMPARISON CHART
# ==========================

# Replace with actual values if needed
lr_accuracy = 0.89
nb_accuracy = 0.86

plt.figure(figsize=(6, 5))

models = [
    "Logistic Regression",
    "Naive Bayes"
]

accuracies = [
    lr_accuracy,
    nb_accuracy
]

plt.bar(
    models,
    accuracies
)

plt.ylim(0, 1)

plt.ylabel("Accuracy")

plt.title(
    "Model Accuracy Comparison"
)

for i, value in enumerate(accuracies):
    plt.text(
        i,
        value + 0.01,
        f"{value:.2f}",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "model_comparison.png"
    )
)

plt.close()


# ==========================
# FINISHED
# ==========================

print("\nVisualization Files Generated")

print("✔ positive_wordcloud.png")
print("✔ negative_wordcloud.png")
print("✔ sentiment_distribution.png")
print("✔ model_comparison.png")
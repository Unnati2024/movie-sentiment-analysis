import os
import sys
import streamlit as st

# Add src folder to path
CURRENT_DIR = os.path.dirname(__file__)

SRC_DIR = os.path.join(
    CURRENT_DIR,
    "..",
    "src"
)

sys.path.append(SRC_DIR)

from predict import predict_sentiment, predict_probability


# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="Movie Sentiment Analyzer",
    page_icon="🎬",
    layout="wide"
)


# ==========================
# PATHS
# ==========================

OUTPUT_DIR = os.path.join(
    CURRENT_DIR,
    "..",
    "outputs"
)


# ==========================
# TITLE
# ==========================

st.title("🎬 Movie Review Sentiment Analyzer")

st.markdown(
    """
Analyze movie reviews using NLP and Machine Learning.

Models Used:
- Logistic Regression
- Naive Bayes (Comparison)

Feature Engineering:
- TF-IDF Vectorization
"""
)

st.divider()


# ==========================
# USER INPUT
# ==========================

review = st.text_area(
    "Enter Movie Review",
    height=200,
    placeholder="Type your review here..."
)


# ==========================
# PREDICTION
# ==========================

if st.button("Analyze Sentiment"):

    if review.strip() == "":

        st.warning(
            "Please enter a review."
        )

    else:

        sentiment, confidence = predict_sentiment(
            review
        )

        probabilities = predict_probability(
            review
        )

        st.subheader("Prediction Result")

        if sentiment == "Positive":

            st.success(
                f"😊 Positive Review ({confidence:.2f}% Confidence)"
            )

        else:

            st.error(
                f"😞 Negative Review ({confidence:.2f}% Confidence)"
            )

        st.subheader("Probability Distribution")

        st.write(
            f"Positive : {probabilities['Positive']}%"
        )

        st.progress(
            probabilities["Positive"] / 100
        )

        st.write(
            f"Negative : {probabilities['Negative']}%"
        )

        st.progress(
            probabilities["Negative"] / 100
        )


st.divider()


# ==========================
# VISUALIZATIONS
# ==========================

st.header("Dataset Insights")


col1, col2 = st.columns(2)

with col1:

    st.subheader("Positive Word Cloud")

    positive_path = os.path.join(
        OUTPUT_DIR,
        "positive_wordcloud.png"
    )

    if os.path.exists(positive_path):
        st.image(
            positive_path,
            use_container_width=True
        )

with col2:

    st.subheader("Negative Word Cloud")

    negative_path = os.path.join(
        OUTPUT_DIR,
        "negative_wordcloud.png"
    )

    if os.path.exists(negative_path):
        st.image(
            negative_path,
            use_container_width=True
        )


st.divider()


# ==========================
# CHARTS
# ==========================

col3, col4 = st.columns(2)

with col3:

    st.subheader(
        "Sentiment Distribution"
    )

    distribution_path = os.path.join(
        OUTPUT_DIR,
        "sentiment_distribution.png"
    )

    if os.path.exists(distribution_path):

        st.image(
            distribution_path,
            use_container_width=True
        )

with col4:

    st.subheader(
        "Model Comparison"
    )

    model_path = os.path.join(
        OUTPUT_DIR,
        "model_comparison.png"
    )

    if os.path.exists(model_path):

        st.image(
            model_path,
            use_container_width=True
        )


st.divider()


# ==========================
# SAMPLE REVIEWS
# ==========================

st.header("Try Sample Reviews")

positive_sample = """
This movie was absolutely fantastic.
The acting, direction and story were brilliant.
"""

negative_sample = """
Worst movie ever made.
Completely boring and a waste of time.
"""

col5, col6 = st.columns(2)

with col5:

    st.success("Positive Example")

    st.code(
        positive_sample,
        language="text"
    )

with col6:

    st.error("Negative Example")

    st.code(
        negative_sample,
        language="text"
    )


st.divider()


# ==========================
# FOOTER
# ==========================

st.markdown(
    """
### Project Highlights

✔ NLP Text Preprocessing

✔ TF-IDF Vectorization

✔ Logistic Regression

✔ Naive Bayes Comparison

✔ Word Cloud Visualization

✔ Sentiment Distribution Analysis

✔ Streamlit Deployment
"""
)
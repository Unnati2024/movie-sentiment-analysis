🎬 Movie Sentiment Analysis

An end-to-end machine learning project that analyzes movie reviews and predicts whether the sentiment is positive or negative. 
The project uses Natural Language Processing (NLP) techniques and a trained ML model to classify user input reviews in real time.

🚀 Project Overview

This system takes movie reviews as input and predicts sentiment using a trained model on the IMDB dataset.
It includes data preprocessing, model training, evaluation, and a simple web interface built with Streamlit for interaction.

Features
Clean and preprocess raw text data
Train ML model on IMDB dataset
Predict sentiment (Positive / Negative)
Real-time user input prediction
Simple Streamlit web UI
Visualizations for dataset insights

Project Structure
movie-sentiment-analysis/
│
├── app/
│   └── app.py              # Streamlit UI
│
├── data/
│   └── IMDB Dataset.csv    # Dataset used
│
├── src/
│   ├── preprocess.py       # Text cleaning & preprocessing
│   ├── train.py            # Model training script
│   ├── predict.py          # Prediction pipeline
│   └── visualize.py        # Data visualization
│
├── requirements.txt        # Dependencies
└── .gitignore


🧪 Example

Input:

"The movie was absolutely amazing with a brilliant storyline."

Output:

Sentiment: Positive 😊
📊 Dataset
IMDB Movie Reviews Dataset
Contains labeled movie reviews:
Positive
Negative

Future Improvements
Use Deep Learning (LSTM / BERT)
Improve accuracy with TF-IDF + hyperparameter tuning
Deploy using AWS / Render / HuggingFace Spaces
Add multi-class sentiment (neutral, mixed)

Author

Unnati
Computer Engineering Student
Passionate about AI, ML, and real-world problem solving

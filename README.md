# 🎬 Sentiment Analysis System

A machine learning web app that detects whether a given text is **positive** or **negative** using NLP techniques.

## 🚀 Live Demo
Type any movie review, tweet, or opinion — get instant sentiment prediction!

## 🛠️ Tech Stack
- **Python** — core language
- **Scikit-learn** — Logistic Regression model
- **NLTK** — text preprocessing
- **TF-IDF Vectorizer** — feature extraction
- **Flask** — web framework
- **HTML/CSS/JS** — frontend interface

## 📊 Model Performance
- Dataset: 50,000 IMDB movie reviews
- Accuracy: **89.17%**
- Features: 10,000 TF-IDF features

## ⚙️ How to Run
```bash
pip install -r requirements.txt
python train_model.py
python app.py
```
Then open http://localhost:5000

## 📁 Project Structure
```
sentiment_analysis/
├── train_model.py    # trains and saves the model
├── test_model.py     # test predictions
├── app.py            # Flask web server
├── templates/
│   └── index.html    # web interface
└── .gitignore
```
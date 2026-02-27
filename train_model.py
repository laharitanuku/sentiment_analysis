# train_model.py
import pandas as pd
import nltk
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Download NLTK tools (run once)
nltk.download('stopwords')
from nltk.corpus import stopwords

# ── STEP 1: Load data ──────────────────────────────────────
print("Loading data...")
df = pd.read_csv('IMDB Dataset.csv')
print(f"Dataset shape: {df.shape}")
print(df['sentiment'].value_counts())

# ── STEP 2: Clean the text ─────────────────────────────────
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()                          # lowercase
    text = re.sub(r'<.*?>', '', text)            # remove HTML tags
    text = re.sub(r'[^a-z\s]', '', text)        # remove punctuation/numbers
    words = text.split()
    words = [w for w in words if w not in stop_words]  # remove stop words
    return ' '.join(words)

print("Cleaning text... (takes ~1 min)")
df['clean_review'] = df['review'].apply(clean_text)

# ── STEP 3: Convert to numbers ─────────────────────────────
# TF-IDF turns words into numbers the model understands
vectorizer = TfidfVectorizer(max_features=10000)
X = vectorizer.fit_transform(df['clean_review'])
y = df['sentiment'].map({'positive': 1, 'negative': 0})

# ── STEP 4: Split data (80% train, 20% test) ───────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── STEP 5: Train the model ────────────────────────────────
print("Training model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ── STEP 6: Evaluate ───────────────────────────────────────
y_pred = model.predict(X_test)
print(f"\n✅ Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred, target_names=['Negative','Positive']))

# ── STEP 7: Save the model ─────────────────────────────────
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))
print("\n✅ Model saved as model.pkl and vectorizer.pkl")
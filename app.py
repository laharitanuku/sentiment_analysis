from flask import Flask, render_template, request, jsonify
import pickle
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

app = Flask(__name__)
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    words = [w for w in text.split() if w not in stop_words]
    return ' '.join(words)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    text = data.get('text', '')
    if not text.strip():
        return jsonify({'error': 'Please enter some text'})
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    result = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    return jsonify({
        'sentiment': 'positive' if result == 1 else 'negative',
        'confidence': round(float(max(proba)) * 100, 1),
        'positive_score': round(float(proba[1]) * 100, 1),
        'negative_score': round(float(proba[0]) * 100, 1)
    })

if __name__ == '__main__':
    app.run(debug=True)
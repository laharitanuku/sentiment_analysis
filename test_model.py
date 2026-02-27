import pickle

model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

def predict(text):
    vec = vectorizer.transform([text.lower()])
    result = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    label = "POSITIVE 😊" if result == 1 else "NEGATIVE 😞"
    confidence = max(prob) * 100
    return f"{label} (Confidence: {confidence:.1f}%)"

print(predict("This movie was absolutely amazing, I loved every second!"))
print(predict("Terrible film, complete waste of time. I hated it."))
print(predict("It was okay, nothing special"))
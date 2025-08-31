from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import nltk

app = Flask(__name__, static_folder='static', template_folder='templates')

# Load models
text_vectorizer = joblib.load('models/text_vectorizer.pkl')
text_model = joblib.load('models/text_classifier.pkl')
title_vectorizer = joblib.load('models/title_vectorizer.pkl')
title_model = joblib.load('models/title_classifier.pkl')

def preprocess_text(text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    tokens = nltk.word_tokenize(str(text).lower())
    return ' '.join([lemmatizer.lemmatize(word) for word in tokens 
                    if word.isalpha() and word not in stop_words])

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    title = data.get('title', '')
    text = data.get('text', '')

    if not text and not title:
        return jsonify({'error': 'No input provided'}), 400

    # Preprocess
    clean_title = preprocess_text(title)
    clean_text = preprocess_text(text)

    # Predict
    title_pred = None
    text_pred = None

    if title:
        title_vec = title_vectorizer.transform([clean_title])
        title_pred = title_model.predict(title_vec)[0]
        title_conf = float(title_model.decision_function(title_vec)[0])

    if text:
        text_vec = text_vectorizer.transform([clean_text])
        text_pred = text_model.predict(text_vec)[0]
        text_conf = float(text_model.decision_function(text_vec)[0])

    # Hybrid decision (prioritize text if available)
    final_pred = text_pred if text else title_pred
    final_conf = text_conf if text else title_conf

    return jsonify({
        'prediction': 'Fake' if final_pred == 1 else 'Real',
        'confidence': final_conf,
        'source': 'text' if text else 'title'
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
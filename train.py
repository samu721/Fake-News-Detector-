import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
from tqdm import tqdm

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

def preprocess_text(text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    tokens = nltk.word_tokenize(str(text).lower())
    return ' '.join([lemmatizer.lemmatize(word) for word in tokens 
                    if word.isalpha() and word not in stop_words])

def train_model():
    # Load data
    df = pd.read_csv('data/fake_or_real_news.csv')
    df['label'] = df['label'].map({'FAKE': 1, 'REAL': 0})

    # Preprocess title and text
    tqdm.pandas()
    df['clean_title'] = df['title'].progress_apply(preprocess_text)
    df['clean_text'] = df['text'].progress_apply(preprocess_text)

    # Train separate models for title and text
    for feature in ['title', 'text']:
        X = df[f'clean_{feature}']
        y = df['label']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Vectorize
        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)

        # Train
        model = PassiveAggressiveClassifier(max_iter=1000, random_state=42)
        model.fit(X_train_vec, y_train)

        # Evaluate
        y_pred = model.predict(X_test_vec)
        print(f"\n{feature.upper()} Model Evaluation:")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print(classification_report(y_test, y_pred))

        # Save models
        joblib.dump(vectorizer, f'models/{feature}_vectorizer.pkl')
        joblib.dump(model, f'models/{feature}_classifier.pkl')

if __name__ == '__main__':
    train_model()
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os


def train_anomaly_detector(data_path: str, model_dir: str = './model'):
    df = pd.read_csv(data_path)
    df['label'] = df['anomaly detection'].apply(
        lambda x: 1 if isinstance(x, str) and x.strip().lower() == 'anomaly' else 0
    )
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'], df['label'], test_size=0.2, random_state=42
    )
    vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(model_dir, 'naive_bayes_model.pkl'))
    joblib.dump(vectorizer, os.path.join(model_dir, 'tfidf_vectorizer.pkl'))
    y_pred = model.predict(X_test_vec)
    report = classification_report(y_test, y_pred, target_names=["Not Anomaly", "Anomaly"])
    matrix = confusion_matrix(y_test, y_pred)
    return report, matrix


def predict_anomaly(text: str, model_dir: str = './model') -> str:
    model = joblib.load(os.path.join(model_dir, 'naive_bayes_model.pkl'))
    vectorizer = joblib.load(os.path.join(model_dir, 'tfidf_vectorizer.pkl'))
    input_vec = vectorizer.transform([text])
    prediction = model.predict(input_vec)[0]
    return "Anomaly" if prediction == 1 else "Not Anomaly"



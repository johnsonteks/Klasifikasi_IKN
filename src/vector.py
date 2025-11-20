from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

def vectorize(texts):
    print("🔧 Melakukan TF-IDF vectorization...")

    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(texts)

    with open("models/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("✅ TF-IDF selesai.")
    return X

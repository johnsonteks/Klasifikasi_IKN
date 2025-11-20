import pickle

def predict(text):
    vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))
    model = pickle.load(open("models/svm.pkl", "rb"))

    X = vectorizer.transform([text])
    pred = model.predict(X)[0]

    return "Aduan" if pred == 1 else "Bukan Aduan"

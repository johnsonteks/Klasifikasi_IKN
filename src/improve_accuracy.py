from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

def improved_vectorizer(texts):
    vectorizer = TfidfVectorizer(
        ngram_range=(1,2),
        max_features=10000,
        min_df=2,
        max_df=0.9
    )
    return vectorizer.fit_transform(texts), vectorizer

def improved_svm(X_train, y_train):
    model = SVC(kernel="linear", C=10, class_weight="balanced")
    model.fit(X_train, y_train)
    return model

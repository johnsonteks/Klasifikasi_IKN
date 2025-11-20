import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier

from imblearn.over_sampling import RandomOverSampler


def split_data(X, y):
    print("📌 Membagi data training dan testing...")
    return train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)


def oversample_data(X_train, y_train):
    print("🔧 Oversampling data (RandomOverSampler)...")

    ros = RandomOverSampler(random_state=42)
    X_resampled, y_resampled = ros.fit_resample(X_train, y_train)

    print("➡ Sebelum:", dict(zip(*np.unique(y_train, return_counts=True))))
    print("➡ Sesudah:", dict(zip(*np.unique(y_resampled, return_counts=True))))

    return X_resampled, y_resampled


def train_all_models(X_train, y_train):
    print("🚀 Training semua model...")

    models = {
        "SVM": SVC(kernel="linear"),
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(),
        "Naive Bayes": MultinomialNB(),
        "KNN": KNeighborsClassifier(n_neighbors=5)
    }

    for name, model in models.items():
        print(f"🔹 Training model: {name}")
        model.fit(X_train, y_train)

    print("🎉 Semua model selesai dilatih!")
    return models

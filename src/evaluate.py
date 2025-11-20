from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import pickle

def evaluate(models, X_test, y_test):
    print("📝 Evaluasi semua model...")

    results = []

    for name, model in models.items():
        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)

        print(f"\n===== {name} =====")
        print("Accuracy:", acc)
        print(classification_report(y_test, pred, zero_division=0))

        results.append({"Model": name, "Accuracy": acc})

        if name == "SVM":
            pickle.dump(model, open("models/svm.pkl", "wb"))

    df = pd.DataFrame(results)
    df.to_csv("models/comparison.csv", index=False)

    print("\n📊 Tabel perbandingan model:")
    print(df)
    return df

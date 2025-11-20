import pandas as pd

def load_and_clean(path="data/dataset.csv"):
    print("📌 Loading dataset...")

    df = pd.read_csv(path)

    df["text_clean"] = df["text_clean"].fillna("")

# KOLOM IS_aDUAN
    if "is_aduan" not in df.columns:
        raise Exception("❌ Kolom 'is_aduan' belum ada! Jalankan 1labeling.py terlebih dahulu.")

    print("✅ Dataset berhasil dimuat!")
    print("Jumlah data:", len(df))

    texts = df["text_clean"]
    labels = df["is_aduan"]

    return df, texts, labels


if __name__ == "__main__":
# tes
    df, texts, labels = load_and_clean()
    print(df.head())

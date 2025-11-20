import pandas as pd

def add_is_aduan(path="data/dataset.csv"):
    df = pd.read_csv(path)

    # NORMALISASI label sentimen
    df["sentiment_label"] = df["sentiment_label"].astype(str).str.lower().str.strip()

    # Mapping dari sentimen → aduan
    aduan_map = {
        "negative": 1,
        "neutral": 0,
        "positive": 0
    }

    df["is_aduan"] = df["sentiment_label"].map(aduan_map)

    # Jika ada yang gagal dimapping
    if df["is_aduan"].isnull().any():
        print("⚠ Ada nilai sentimen yang tidak terdeteksi mapping!")
        print(df[df["is_aduan"].isnull()]["sentiment_label"].value_counts())
        return

    df.to_csv(path, index=False)
    print("Label is_aduan berhasil dibuat dan disimpan!")

if __name__ == "__main__":
    add_is_aduan()

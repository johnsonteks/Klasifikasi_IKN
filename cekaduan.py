import pandas as pd

# 1. Tentukan path ke file CSV
file_path = 'data/dataset.csv'

try:
    # 2. Baca file CSV ke dalam DataFrame
    df = pd.read_csv(file_path)

    # 3. Hitung jumlah kemunculan unik di kolom 'is_aduan'
    # value_counts() adalah method pandas yang sangat berguna untuk ini.
    jumlah_nilai = df['sentiment_label'].value_counts()

    # 4. Tampilkan hasilnya
    print(f"✅ Hasil perhitungan nilai 1 dan 0 di kolom 'is_aduan':\n")
    print(jumlah_nilai)

    # Catatan:
    # Jika Anda ingin menyimpan nilai tersebut ke variabel terpisah, Anda bisa mengaksesnya seperti ini:
    # jumlah_1 = jumlah_nilai.get(1, 0) # Mengambil jumlah nilai 1, default 0 jika tidak ada
    # jumlah_0 = jumlah_nilai.get(0, 0) # Mengambil jumlah nilai 0, default 0 jika tidak ada

except FileNotFoundError:
    print(f"❌ ERROR: File tidak ditemukan di path: {file_path}")
except KeyError:
    print(f"❌ ERROR: Kolom 'is_aduan' tidak ditemukan dalam file CSV.")
except Exception as e:
    print(f"❌ Terjadi kesalahan lain: {e}")
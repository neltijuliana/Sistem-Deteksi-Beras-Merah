
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "data_pemeriksa"

MODEL_PATH = (
    BASE_DIR / "model" / "Pemeriksa_Beras_Merah_v4.keras"
)

IMAGE_SIZE = (224, 224)

# ==========================================
# 2. MEMUAT MODEL
# ==========================================

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# ==========================================
# 3. PENGATURAN DATASET
# ==========================================

extensions = {".jpg", ".jpeg", ".png", ".webp"}

kelas = {
    "beras_merah": 0,
    "bukan_beras_merah": 1
}

hasil = {
    "beras_merah": {"benar": 0, "salah": 0},
    "bukan_beras_merah": {"benar": 0, "salah": 0}
}

kesalahan = []

# ==========================================
# 4. EVALUASI GAMBAR
# ==========================================

for nama_kelas, label_asli in kelas.items():

    folder = DATASET_DIR / nama_kelas

    gambar_list = [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]

    print(f"\nMemeriksa kelas: {nama_kelas}")
    print(f"Jumlah gambar: {len(gambar_list)}")

    for image_path in gambar_list:

        try:
            image = Image.open(image_path).convert("RGB")
            image = image.resize(IMAGE_SIZE)

            image_array = np.asarray(
                image,
                dtype=np.float32
            )

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            prediction = model.predict(
                image_array,
                verbose=0
            )[0][0]

            label_prediksi = 1 if prediction >= 0.5 else 0

            if label_prediksi == label_asli:
                hasil[nama_kelas]["benar"] += 1
            else:
                hasil[nama_kelas]["salah"] += 1

                kesalahan.append({
                    "file": str(image_path.relative_to(BASE_DIR)),
                    "kelas_asli": nama_kelas,
                    "prediksi": (
                        "bukan_beras_merah"
                        if label_prediksi == 1
                        else "beras_merah"
                    ),
                    "nilai": float(prediction)
                })

        except Exception as error:
            print(f"Gagal membaca {image_path}: {error}")

# ==========================================
# 5. MENAMPILKAN HASIL
# ==========================================

total_benar = sum(
    data["benar"] for data in hasil.values()
)

total_salah = sum(
    data["salah"] for data in hasil.values()
)

total_gambar = total_benar + total_salah

print("\n================================")
print("HASIL EVALUASI MODEL PEMERIKSA")
print("================================")

for nama_kelas, data in hasil.items():

    total = data["benar"] + data["salah"]

    print(f"\n{nama_kelas.upper()}")
    print("Benar :", data["benar"])
    print("Salah :", data["salah"])
    print("Total :", total)

print("\n================================")
print("RINGKASAN")
print("================================")

print("Total gambar :", total_gambar)
print("Prediksi benar:", total_benar)
print("Prediksi salah:", total_salah)

if total_gambar > 0:
    accuracy = total_benar / total_gambar * 100
    print(f"Accuracy keseluruhan: {accuracy:.2f}%")

print("\n================================")
print("DAFTAR GAMBAR YANG SALAH")
print("================================")

if kesalahan:

    for item in kesalahan:
        print("\nFile:", item["file"])
        print("Kelas asli:", item["kelas_asli"])
        print("Prediksi:", item["prediksi"])
        print(f"Nilai prediksi: {item['nilai']:.4f}")

else:
    print("Tidak ditemukan kesalahan prediksi.")

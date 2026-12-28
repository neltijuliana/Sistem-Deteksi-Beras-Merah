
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
    BASE_DIR / "model" / "Pemeriksa_Beras_Merah_v3.keras"
)

IMAGE_SIZE = (224, 224)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# ==========================================
# 2. MEMUAT MODEL
# ==========================================

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model berhasil dimuat.")

# ==========================================
# 3. MENGAMBIL NILAI PREDIKSI
# ==========================================

data = []

folder_beras_merah = DATASET_DIR / "beras_merah"
folder_bukan_beras = DATASET_DIR / "bukan_beras_merah"

daftar_folder = [
    (folder_beras_merah, "Beras Merah"),
    (folder_bukan_beras, "Bukan Beras Merah")
]

for folder, label_asli in daftar_folder:

    gambar_list = [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]

    print(f"\nMemeriksa {label_asli}: {len(gambar_list)} gambar")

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

            prediction = float(
                model.predict(image_array, verbose=0)[0][0]
            )

            data.append({
                "label": label_asli,
                "prediction": prediction,
                "file": image_path.name
            })

        except Exception as error:
            print("Gagal membaca:", image_path.name, error)

# ==========================================
# 4. EVALUASI BEBERAPA THRESHOLD
# ==========================================

thresholds = [
    0.50,
    0.51,
    0.52,
    0.5213,
    0.525,
    0.53,
    0.535,
    0.54,
    0.545,
    0.55
]

print("\n==============================================")
print("HASIL EVALUASI THRESHOLD")
print("==============================================")

print(
    f"{'Threshold':<12}"
    f"{'Benar Merah':<15}"
    f"{'Salah Tolak':<15}"
    f"{'Benar Nonmerah':<17}"
    f"{'Salah Terima':<15}"
    f"{'Akurasi':<10}"
)

total = len(data)

for threshold in thresholds:

    benar_merah = 0
    salah_tolak = 0
    benar_nonmerah = 0
    salah_terima = 0

    for item in data:

        # Nilai di bawah threshold = Beras Merah
        prediksi_merah = item["prediction"] < threshold

        aktual_merah = item["label"] == "Beras Merah"

        if aktual_merah and prediksi_merah:
            benar_merah += 1

        elif aktual_merah and not prediksi_merah:
            salah_tolak += 1

        elif not aktual_merah and not prediksi_merah:
            benar_nonmerah += 1

        else:
            salah_terima += 1

    akurasi = (
        (benar_merah + benar_nonmerah) / total * 100
        if total else 0
    )

    print(
        f"{threshold:<12.2f}"
        f"{benar_merah:<15}"
        f"{salah_tolak:<15}"
        f"{benar_nonmerah:<17}"
        f"{salah_terima:<15}"
        f"{akurasi:.2f}%"
    )

print("\nJumlah gambar yang berhasil dievaluasi:", total)
print("Evaluasi selesai.")

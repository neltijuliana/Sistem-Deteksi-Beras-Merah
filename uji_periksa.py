
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "Pemeriksa_Beras_Merah_v4.keras"

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)


def periksa_gambar(image_path):

    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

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

    print("\nHASIL PEMERIKSAAN GAMBAR")
    print("-------------------------------")
    print(f"Nilai prediksi: {prediction:.6f}")
    print(f"Beras merah: {(1 - prediction) * 100:.2f}%")
    print(f"Bukan beras merah: {prediction * 100:.2f}%")

    if prediction >= 0.5:
        print("Hasil: BUKAN BERAS MERAH")
    else:
        print("Hasil: BERAS MERAH")


lokasi_gambar = input(
    "\nMasukkan lokasi gambar: "
).strip().strip('"')

if Path(lokasi_gambar).exists():
    periksa_gambar(lokasi_gambar)
else:
    print("Gambar tidak ditemukan!")

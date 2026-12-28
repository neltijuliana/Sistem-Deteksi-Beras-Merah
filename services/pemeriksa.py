
import tensorflow as tf
import numpy as np
from PIL import Image

from config import BASE_DIR


# ==========================================
# 1. MEMUAT MODEL PEMERIKSA
# ==========================================

MODEL_PEMERIKSA_PATH = (
    BASE_DIR / "model" / "Pemeriksa_Beras_Merah_v4.keras"
)

THRESHOLD = 0.60

model_pemeriksa = tf.keras.models.load_model(
    MODEL_PEMERIKSA_PATH,
    compile=False
)


# ==========================================
# 2. FUNGSI PEMERIKSAAN GAMBAR
# ==========================================

def periksa_beras_merah(image_path):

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

    prediction = model_pemeriksa.predict(
        image_array,
        verbose=0
    )[0][0]

    print("Nilai prediksi:", float(prediction))
    print("Threshold:", THRESHOLD)

    # Nilai prediksi di bawah threshold
    # dikategorikan sebagai beras merah

    if prediction >= THRESHOLD:

        return {
            "is_red_rice": False,
            "confidence": float(prediction * 100)
        }

    return {
        "is_red_rice": True,
        "confidence": float((1 - prediction) * 100)
    }

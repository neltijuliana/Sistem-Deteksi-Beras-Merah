
import zipfile
import json

import tensorflow as tf

from pathlib import Path
from tensorflow.keras import layers

from config import MODEL_PATH


# ==========================================
# 1. MENENTUKAN FILE MODEL BARU
# ==========================================

NEW_MODEL_PATH = MODEL_PATH.with_name(
    "ResNet50_Beras_Merah_Compatible.keras"
)


# ==========================================
# 2. MEMBERSIHKAN KONFIGURASI MODEL
# ==========================================

def clean_config(data):

    if isinstance(data, dict):

        cleaned = {}

        for key, value in data.items():

            # Menghapus konfigurasi kuantisasi
            # yang bernilai None
            if key == "quantization_config" and value is None:
                continue

            cleaned[key] = clean_config(value)

        return cleaned

    elif isinstance(data, list):

        return [clean_config(item) for item in data]

    return data


# ==========================================
# 3. MEMBUAT SALINAN MODEL
# ==========================================

print("Membaca model asli...")

with zipfile.ZipFile(MODEL_PATH, "r") as source:

    with zipfile.ZipFile(
        NEW_MODEL_PATH,
        "w",
        compression=zipfile.ZIP_DEFLATED
    ) as destination:

        for item in source.infolist():

            content = source.read(item.filename)

            if item.filename == "config.json":

                config = json.loads(content)

                config = clean_config(config)

                content = json.dumps(config).encode("utf-8")

            destination.writestr(item, content)


print("Salinan model berhasil dibuat!")


# ==========================================
# 4. REGISTRASI CUSTOM LAYER
# ==========================================

@tf.keras.utils.register_keras_serializable(package="RiceCNN")
class ResNet50Preprocessing(layers.Layer):

    def call(self, inputs):
        return tf.keras.applications.resnet50.preprocess_input(inputs)

    def get_config(self):
        return super().get_config()


# ==========================================
# 5. MEMUAT MODEL HASIL PERBAIKAN
# ==========================================

print("Mencoba memuat model...")

model = tf.keras.models.load_model(
    NEW_MODEL_PATH,
    custom_objects={
        "ResNet50Preprocessing": ResNet50Preprocessing,
        "preprocess_input": tf.keras.applications.resnet50.preprocess_input
    },
    compile=False
)


# ==========================================
# 6. MENAMPILKAN HASIL
# ==========================================

print("\nMODEL BERHASIL DIMUAT!")

print("Lokasi:", NEW_MODEL_PATH)
print("Input:", model.input_shape)
print("Output:", model.output_shape)

model.summary()

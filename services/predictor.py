from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import layers
from tensorflow.keras.applications.resnet50 import preprocess_input

from config import CLASS_NAMES, IMAGE_SIZE, MODEL_PATH


# ==========================================
# 1. KOMPATIBILITAS DESERIALISASI MODEL
# ==========================================

_ORIG_DENSE_INIT = tf.keras.layers.Dense.__init__


def _patched_dense_init(self, *args, **kwargs):
  """Menghapus argumen 'quantization_config' agar kompatibel lintas versi Keras."""
  kwargs.pop("quantization_config", None)
  _ORIG_DENSE_INIT(self, *args, **kwargs)


tf.keras.layers.Dense.__init__ = _patched_dense_init


@tf.keras.utils.register_keras_serializable(package="RiceCNN")
class ResNet50Preprocessing(layers.Layer):
  """Layer pembungkus preprocess_input jika tersimpan di dalam file model."""

  def call(self, inputs):
    return preprocess_input(tf.cast(inputs, tf.float32))

  def get_config(self):
    return super().get_config()


# ==========================================
# 2. PEMUATAN MODEL RESNET50
# ==========================================


def _load_resnet_model():
  if not MODEL_PATH.exists():
    raise FileNotFoundError(f"File model tidak ditemukan: {MODEL_PATH}")

  loaded_model = tf.keras.models.load_model(
      MODEL_PATH,
      custom_objects={
          "ResNet50Preprocessing": ResNet50Preprocessing,
          "preprocess_input": preprocess_input,
      },
      compile=False,
  )

  print(f"[INFO] Model ResNet50 berhasil dimuat: {MODEL_PATH}")
  print(f"[INFO] Urutan kelas aktif: {CLASS_NAMES} | IMAGE_SIZE: {IMAGE_SIZE}")
  print(
      "[DEBUG] Layer model:",
      [layer.name for layer in loaded_model.layers],
  )
  return loaded_model


model = _load_resnet_model()


# ==========================================
# 3. FUNGSI PREDIKSI GAMBAR
# ==========================================


# Rasio crop persegi di tengah foto:
#   1.0  = persegi terbesar di tengah foto (tanpa zoom, butir beras tidak melar)
#   0.71 = sama dengan crop pada data training
CROP_RATIO = 1.0

# True = simpan gambar 224 x 224 yang benar-benar dilihat model (untuk pemeriksaan visual)
SIMPAN_INPUT_DEBUG = False


def _crop_tengah(image, ratio=CROP_RATIO):
  """Crop persegi di bagian tengah: sisi = ratio x sisi terpendek citra."""
  width, height = image.size
  side = int(min(width, height) * ratio)
  left = (width - side) // 2
  top = (height - side) // 2
  return image.crop((left, top, left + side, top + side))


def _prepare_image_batch(image_path):
  """Cropping -> Resize -> Normalisasi."""
  with Image.open(image_path) as img:
    cropped = _crop_tengah(img.convert("RGB"))                   # 1. Cropping

  image_array = np.asarray(cropped, dtype=np.uint8)
  resized_u8 = cv2.resize(                                       # 2. Resize
      image_array, IMAGE_SIZE, interpolation=cv2.INTER_AREA
  )

  if SIMPAN_INPUT_DEBUG:
    debug_path = Path(image_path).parent / "debug_input.jpg"
    cv2.imwrite(str(debug_path), cv2.cvtColor(resized_u8, cv2.COLOR_RGB2BGR))

  resized = resized_u8.astype(np.float32)
  image_batch = np.expand_dims(resized, axis=0)
  return preprocess_input(image_batch)                           # 3. Normalisasi


def predict_image(image_path):
  """Menjalankan prediksi kelas kontaminasi beras merah."""
  if model is None:
    raise RuntimeError(
        f"Model ResNet50 belum berhasil dimuat dari {MODEL_PATH}."
    )

  input_batch = _prepare_image_batch(image_path)
  prediction = model.predict(input_batch, verbose=0)
  probabilities = np.asarray(prediction[0], dtype=np.float64)

  if len(probabilities) != len(CLASS_NAMES):
    raise ValueError(
        f"Jumlah output model ({len(probabilities)}) tidak sesuai dengan"
        f" jumlah CLASS_NAMES ({len(CLASS_NAMES)})."
    )

  class_probabilities = {
      class_name: float(prob * 100.0)
      for class_name, prob in zip(CLASS_NAMES, probabilities)
  }

  predicted_index = int(np.argmax(probabilities))
  predicted_class = CLASS_NAMES[predicted_index]
  confidence = float(probabilities[predicted_index] * 100.0)

  probabilities_pct = {k: round(v, 2) for k, v in class_probabilities.items()}
  print(
      f"[DEBUG] File: {Path(image_path).name} | "
      f"Raw: {np.round(probabilities, 4)} | "
      f"Probabilitas (%): {probabilities_pct}"
  )

  return {
      "predicted_class": predicted_class,
      "confidence": confidence,
      "probabilities": class_probabilities,
  }
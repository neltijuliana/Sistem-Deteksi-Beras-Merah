
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from pathlib import Path

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "data_pemeriksa"
MODEL_DIR = BASE_DIR / "model"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30
SEED = 123

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. MEMERIKSA DATASET
# ==========================================

folder_beras_merah = DATASET_DIR / "beras_merah"
folder_bukan_beras = DATASET_DIR / "bukan_beras_merah"

folder_normal = folder_beras_merah / "Normal"
folder_jamur = folder_beras_merah / "Jamur"
folder_kutu = folder_beras_merah / "Kutu"

# Ekstensi gambar yang diperbolehkan
EKSTENSI_GAMBAR = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def hitung_gambar(folder):
    if not folder.exists():
        raise FileNotFoundError(
            f"Folder tidak ditemukan: {folder}"
        )

    return sum(
        1 for file in folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in EKSTENSI_GAMBAR
    )


jumlah_normal = hitung_gambar(folder_normal)
jumlah_jamur = hitung_gambar(folder_jamur)
jumlah_kutu = hitung_gambar(folder_kutu)
jumlah_bukan_beras = hitung_gambar(folder_bukan_beras)

jumlah_beras_merah = (
    jumlah_normal + jumlah_jamur + jumlah_kutu
)

total_data = jumlah_beras_merah + jumlah_bukan_beras

print("\n===================================")
print("PEMERIKSAAN DATASET")
print("===================================")
print(f"Normal             : {jumlah_normal}")
print(f"Jamur              : {jumlah_jamur}")
print(f"Kutu               : {jumlah_kutu}")
print(f"Total beras merah  : {jumlah_beras_merah}")
print(f"Bukan beras merah  : {jumlah_bukan_beras}")
print("-----------------------------------")
print(f"Total seluruh data : {total_data}")
print("===================================")

if total_data == 0:
    raise ValueError("Dataset tidak memiliki gambar.")

if jumlah_beras_merah == 0 or jumlah_bukan_beras == 0:
    raise ValueError("Salah satu kelas tidak memiliki gambar.")

# ==========================================
# 3. MEMUAT DATASET
# ==========================================

class_names = [
    "beras_merah",
    "bukan_beras_merah"
]

train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=class_names
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=class_names,
    shuffle=False
)

print("\nUrutan kelas:", train_dataset.class_names)

# ==========================================
# 4. CLASS WEIGHTING
# ==========================================

class_weight = {
    0: total_data / (2 * jumlah_beras_merah),
    1: total_data / (2 * jumlah_bukan_beras)
}

print("\nCLASS WEIGHT")
print("-----------------------------------")
print(f"Beras merah       : {class_weight[0]:.4f}")
print(f"Bukan beras merah : {class_weight[1]:.4f}")

# ==========================================
# 5. OPTIMASI DATASET
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(
    buffer_size=AUTOTUNE
)

validation_dataset = validation_dataset.prefetch(
    buffer_size=AUTOTUNE
)

# ==========================================
# 6. DATA AUGMENTATION
# ==========================================

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.10),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.15)
])

# ==========================================
# 7. MEMUAT MOBILENETV2
# ==========================================

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

# ==========================================
# 8. MEMBANGUN MODEL
# ==========================================

inputs = layers.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)

x = layers.Rescaling(
    1.0 / 127.5,
    offset=-1
)(x)

x = base_model(
    x,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = models.Model(
    inputs=inputs,
    outputs=outputs
)

# ==========================================
# 9. KOMPILASI MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

model.summary()

# ==========================================
# 10. CALLBACK PELATIHAN
# ==========================================

MODEL_PATH = MODEL_DIR / "Pemeriksa_Beras_Merah_v4.keras"

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]

# ==========================================
# 11. PELATIHAN MODEL
# ==========================================

print("\n===================================")
print("MEMULAI PELATIHAN MOBILENETV2 V4")
print("===================================")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    class_weight=class_weight,
    callbacks=callbacks
)

# ==========================================
# 12. HASIL PELATIHAN
# ==========================================

print("\n===================================")
print("PELATIHAN SELESAI")
print("===================================")

print("Jumlah data:", total_data)
print("Epoch maksimum:", EPOCHS)
print("Model terbaik disimpan di:")
print(MODEL_PATH)

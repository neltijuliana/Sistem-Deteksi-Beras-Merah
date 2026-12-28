
from pathlib import Path

DATASET_DIR = Path("data_pemeriksa")

folders = [
    DATASET_DIR / "beras_merah" / "Normal",
    DATASET_DIR / "beras_merah" / "Jamur",
    DATASET_DIR / "beras_merah" / "Kutu",
    DATASET_DIR / "bukan_beras_merah"
]

total = 0

for folder in folders:

    if not folder.exists():
        print(f"Folder tidak ditemukan: {folder}")
        continue

    images = [
        file for file in folder.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
    ]

    jumlah = len(images)
    total += jumlah

    print(f"{folder}: {jumlah} gambar")

print("-" * 40)
print(f"Total gambar: {total}")

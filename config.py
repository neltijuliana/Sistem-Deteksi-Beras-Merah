from pathlib import Path

# Folder utama proyek
BASE_DIR = Path(__file__).resolve().parent

# Lokasi model CNN
MODEL_PATH = BASE_DIR / "model" / "ResNet50_Beras_Merah_Terbaikv2.keras"

# Folder penyimpanan gambar
UPLOAD_FOLDER = BASE_DIR / "uploads"

# Ukuran gambar input
IMAGE_SIZE = (224, 224)

# Urutan kelas sesuai pelatihan model
CLASS_NAMES = ["Jamur", "Kutu", "Normal"]

# Format gambar yang diperbolehkan
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

# Batas ukuran unggahan: 10 MB
MAX_CONTENT_LENGTH = 10 * 1024 * 1024

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, send_from_directory, jsonify
)
from werkzeug.utils import secure_filename
from pathlib import Path
import uuid

from config import (
    BASE_DIR,
    UPLOAD_FOLDER,
    MAX_CONTENT_LENGTH,
    ALLOWED_EXTENSIONS
)

from services.predictor import predict_image
from services.pemeriksa import periksa_beras_merah


# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

app = Flask(__name__)

app.secret_key = "ricedetect-secret-key"

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. VALIDASI FORMAT GAMBAR
# ==========================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# ==========================================
# 3. HALAMAN HOME
# ==========================================

@app.route("/")
def home():

    return render_template("home.html")


# ==========================================
# 4. PEMERIKSAAN GAMBAR SAAT DIPILIH
# ==========================================

@app.route("/periksa-gambar", methods=["POST"])
def periksa_gambar():

    if "gambar" not in request.files:
        return jsonify({
            "success": False,
            "message": "Silakan pilih gambar terlebih dahulu."
        }), 400

    file = request.files["gambar"]

    if file.filename == "":
        return jsonify({
            "success": False,
            "message": "Belum ada gambar yang dipilih."
        }), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "message": "Format gambar harus JPG, JPEG, PNG, atau WEBP."
        }), 400

    original_name = secure_filename(file.filename)
    extension = Path(original_name).suffix.lower()
    filename = f"{uuid.uuid4().hex}{extension}"

    image_path = UPLOAD_FOLDER / filename

    try:

        # Menyimpan gambar sementara
        file.save(image_path)

        # Memeriksa gambar menggunakan MobileNetV2
        hasil_pemeriksaan = periksa_beras_merah(image_path)

        # Mengirim hasil pemeriksaan ke halaman deteksi
        return jsonify({
            "success": True,
            "is_red_rice": hasil_pemeriksaan["is_red_rice"]
        })

    except Exception as error:

        print("Kesalahan pemeriksaan gambar:", error)

        return jsonify({
            "success": False,
            "message": "Terjadi kesalahan saat memeriksa gambar."
        }), 500

    finally:

        # Menghapus gambar sementara
        image_path.unlink(missing_ok=True)


# ==========================================
# 5. HALAMAN DETEKSI
# ==========================================

@app.route("/deteksi", methods=["GET", "POST"])
def deteksi():

    if request.method == "POST":

        # Memeriksa apakah file dikirim
        if "gambar" not in request.files:
            flash("Silakan pilih gambar terlebih dahulu.")
            return redirect(url_for("deteksi"))

        file = request.files["gambar"]

        # Memeriksa apakah file dipilih
        if file.filename == "":
            flash("Belum ada gambar yang dipilih.")
            return redirect(url_for("deteksi"))

        # Memeriksa format file
        if not allowed_file(file.filename):
            flash("Format gambar harus JPG, JPEG, PNG, atau WEBP.")
            return redirect(url_for("deteksi"))

        # Membuat nama file unik
        original_name = secure_filename(file.filename)
        extension = Path(original_name).suffix.lower()
        filename = f"{uuid.uuid4().hex}{extension}"

        # Menyimpan gambar
        image_path = UPLOAD_FOLDER / filename
        file.save(image_path)

        try:

            # ======================================
            # PEMERIKSAAN GAMBAR MENGGUNAKAN MOBILENETV2
            # ======================================

            hasil_pemeriksaan = periksa_beras_merah(image_path)

            # Jika gambar bukan beras merah
            if not hasil_pemeriksaan["is_red_rice"]:

                image_path.unlink(missing_ok=True)

                flash(
                    "Gambar yang diunggah bukan beras merah. "
                    "Silakan unggah gambar beras merah."
                )

                return redirect(url_for("deteksi"))

            # ======================================
            # DETEKSI KONTAMINASI MENGGUNAKAN RESNET50
            # ======================================

            result = predict_image(image_path)

            return render_template(
                "hasil.html",
                filename=filename,
                result=result
            )

        except Exception as error:

            print("Kesalahan prediksi:", error)

            image_path.unlink(missing_ok=True)

            flash("Terjadi kesalahan saat memproses gambar.")
            return redirect(url_for("deteksi"))

    return render_template("deteksi.html")


# ==========================================
# 6. MENAMPILKAN GAMBAR HASIL UNGGAHAN
# ==========================================

@app.route("/uploads/<filename>")
def uploaded_file(filename):

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# ==========================================
# 7. HALAMAN TENTANG
# ==========================================

@app.route("/tentang")
def tentang():

    return render_template("tentang.html")


# ==========================================
# 8. MENJALANKAN APLIKASI
# ==========================================

if __name__ == "__main__":

    app.run(debug=True)

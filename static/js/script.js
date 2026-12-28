
// =====================================
// PREVIEW GAMBAR SEBELUM DETEKSI
// =====================================

document.addEventListener("DOMContentLoaded", function () {

    const imageInput = document.getElementById("gambar");
    const previewContainer = document.getElementById("image-preview");
    const previewImage = document.getElementById("preview-img");
    const fileName = document.getElementById("file-name");

    // Memeriksa apakah elemen unggah tersedia
    if (!imageInput) {
        return;
    }

    imageInput.addEventListener("change", function () {

        const file = this.files[0];

        if (file) {

            // Memeriksa jenis file
            if (!file.type.startsWith("image/")) {
                alert("Silakan pilih file gambar yang valid.");
                this.value = "";
                previewContainer.style.display = "none";
                fileName.textContent = "Pilih gambar untuk diunggah";
                return;
            }

            // Menampilkan nama gambar
            fileName.textContent = file.name;

            // Membaca gambar
            const reader = new FileReader();

            reader.onload = function (event) {

                previewImage.src = event.target.result;
                previewContainer.style.display = "block";

            };

            reader.readAsDataURL(file);

        } else {

            previewContainer.style.display = "none";
            fileName.textContent = "Pilih gambar untuk diunggah";

        }

    });

});

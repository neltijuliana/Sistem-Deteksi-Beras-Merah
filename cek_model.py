
import zipfile
import json

from config import MODEL_PATH

with zipfile.ZipFile(MODEL_PATH, "r") as model_file:

    print("Daftar isi model:")
    for name in model_file.namelist():
        print("-", name)

    print("\nMemeriksa konfigurasi model...")

    config = json.loads(
        model_file.read("config.json")
    )

    for layer in config["config"]["layers"]:

        if layer["class_name"] == "Dense":

            print("\nDitemukan layer Dense:")
            print(json.dumps(
                layer["config"],
                indent=4
            ))

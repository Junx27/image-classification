import json
import requests
import numpy as np
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl
from PIL import Image

import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image as keras_image

# ── Konstanta ────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
MODEL_PATH  = BASE_DIR / "model_custom.keras"
LABELS_PATH = BASE_DIR / "class_names.json"
IMG_SIZE    = (224, 224)

# ── Load model saat startup ──────────────────────────────────────────────────
print("Memuat model...")
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model tidak ditemukan: {MODEL_PATH}\n"
        "Jalankan notebook.ipynb terlebih dahulu untuk melatih dan menyimpan model."
    )
if not LABELS_PATH.exists():
    raise FileNotFoundError(
        f"Label tidak ditemukan: {LABELS_PATH}\n"
        "Jalankan notebook.ipynb terlebih dahulu."
    )

model       = tf.keras.models.load_model(str(MODEL_PATH))
class_names = json.loads(LABELS_PATH.read_text())
print(f"Model siap. Kelas: {class_names}")

# ── FastAPI ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Image Detection API",
    description="Kirim URL gambar, dapatkan hasil deteksi dari model custom.",
    version="1.0.0",
)


# ── Schema request ───────────────────────────────────────────────────────────
class DetectRequest(BaseModel):
    url: HttpUrl
    top_k: int = 3


# ── Helper ───────────────────────────────────────────────────────────────────
def download_image(url: str) -> Image.Image:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }
    try:
        r = requests.get(url, headers=headers, timeout=15)
        r.raise_for_status()
    except requests.exceptions.HTTPError as e:
        raise HTTPException(status_code=400, detail=f"Gagal mengunduh gambar: {e}")
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=400, detail=f"Error koneksi: {e}")

    try:
        img = Image.open(BytesIO(r.content)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=422, detail="URL bukan gambar yang valid.")

    return img


def run_prediction(img: Image.Image, top_k: int) -> list[dict]:
    arr   = keras_image.img_to_array(img.resize(IMG_SIZE))
    arr   = preprocess_input(np.expand_dims(arr, axis=0))
    preds = model.predict(arr, verbose=0)[0]

    top_indices = np.argsort(preds)[::-1][:top_k]
    return [
        {
            "rank":       int(i + 1),
            "label":      class_names[idx],
            "confidence": round(float(preds[idx]) * 100, 2),
        }
        for i, idx in enumerate(top_indices)
    ]


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/", summary="Cek status API")
def root():
    return {
        "status": "ok",
        "model":  MODEL_PATH.name,
        "kelas":  class_names,
    }


@app.post("/detect", summary="Deteksi gambar dari URL")
def detect(body: DetectRequest):
    """
    Kirim URL gambar, API akan mendeteksi isinya menggunakan model custom.

    - **url**: URL langsung ke file gambar (.jpg / .png)
    - **top_k**: jumlah prediksi teratas yang dikembalikan (default 3)
    """
    img     = download_image(str(body.url))
    results = run_prediction(img, body.top_k)

    return {
        "url":        str(body.url),
        "prediksi":   results,
        "label_utama": results[0]["label"],
        "confidence":  f"{results[0]['confidence']}%",
    }

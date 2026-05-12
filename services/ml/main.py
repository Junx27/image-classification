import json
import os
import threading
import requests
import numpy as np
from io import BytesIO
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl
from PIL import Image

import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image as keras_image

# ── Konstanta ────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
MODEL_PATH   = BASE_DIR / "model_custom.keras"
LABELS_PATH  = BASE_DIR / "class_names.json"
DATASET_DIR  = Path(os.getenv("DATASET_DIR", "/app/dataset"))
IMG_SIZE     = (224, 224)
BATCH_SIZE   = 8
SEED         = 42

# ── State global ─────────────────────────────────────────────────────────────
model        = None
class_names  = []
training_lock = threading.Lock()
training_status = {"running": False, "message": "idle", "last_result": None}


def get_minio_client():
    from minio import Minio
    return Minio(
        os.getenv("MINIO_ENDPOINT", "minio:9000"),
        access_key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
        secret_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
        secure=False,
    )


def load_model_from_disk():
    global model, class_names
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Label tidak ditemukan: {LABELS_PATH}")
    model       = tf.keras.models.load_model(str(MODEL_PATH))
    class_names = json.loads(LABELS_PATH.read_text())
    print(f"Model dimuat. Kelas: {class_names}")


# Load saat startup
print("Memuat model...")
try:
    load_model_from_disk()
except FileNotFoundError as e:
    print(f"WARNING: {e}")
    print("Model belum ada. Jalankan POST /train untuk melatih model pertama kali.")

# ── FastAPI ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ML Service",
    description="Image detection & training service.",
    version="2.0.0",
)


# ── Schema ───────────────────────────────────────────────────────────────────
class DetectRequest(BaseModel):
    url: HttpUrl
    top_k: int = 3

class TrainRequest(BaseModel):
    epochs_phase1: int = 10
    epochs_phase2: int = 10


# ── Helper ───────────────────────────────────────────────────────────────────
def download_image(url: str) -> Image.Image:
    headers = {"User-Agent": "Mozilla/5.0 Chrome/124.0.0.0"}
    try:
        r = requests.get(url, headers=headers, timeout=15)
        r.raise_for_status()
    except requests.exceptions.HTTPError as e:
        raise HTTPException(status_code=400, detail=f"Gagal mengunduh gambar: {e}")
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=400, detail=f"Error koneksi: {e}")
    try:
        return Image.open(BytesIO(r.content)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=422, detail="URL bukan gambar yang valid.")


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


def do_training(epochs_phase1: int, epochs_phase2: int):
    """Jalankan training di background thread."""
    global model, class_names, training_status

    import tempfile
    import shutil

    tmp_dir = None
    try:
        training_status["running"] = True
        training_status["message"] = "Mengambil daftar gambar dari MinIO..."

        # ── 1. Ambil daftar gambar dari MinIO ────────────────────────────────
        minio_client = get_minio_client()
        bucket       = os.getenv("MINIO_BUCKET", "detections")

        # List semua objek di prefix dataset/
        objects = list(minio_client.list_objects(bucket, prefix="dataset/", recursive=True))
        if not objects:
            raise ValueError("Tidak ada gambar di MinIO bucket prefix 'dataset/'. Upload gambar dulu.")

        # Kelompokkan per label
        label_files: dict[str, list[str]] = {}
        for obj in objects:
            # format: dataset/{label}/{filename}
            parts = obj.object_name.split("/")
            if len(parts) < 3:
                continue
            label = parts[1]
            label_files.setdefault(label, []).append(obj.object_name)

        if len(label_files) < 2:
            raise ValueError(f"Hanya ada {len(label_files)} kelas. Minimal 2 kelas diperlukan.")

        for label, files in label_files.items():
            if len(files) < 2:
                raise ValueError(f"Kelas '{label}' hanya punya {len(files)} gambar (min 2).")

        # ── 2. Download ke folder temporary ──────────────────────────────────
        tmp_dir = tempfile.mkdtemp(prefix="recognition_train_")
        training_status["message"] = f"Mendownload {len(objects)} gambar dari MinIO..."

        total = sum(len(v) for v in label_files.values())
        downloaded = 0
        for label, object_keys in label_files.items():
            label_dir = Path(tmp_dir) / label
            label_dir.mkdir(parents=True, exist_ok=True)
            for key in object_keys:
                filename = Path(key).name
                dest     = label_dir / filename
                minio_client.fget_object(bucket, key, str(dest))
                downloaded += 1
                if downloaded % 10 == 0:
                    training_status["message"] = f"Download {downloaded}/{total} gambar..."

        training_status["message"] = f"Download selesai ({total} gambar). Memulai training..."

        # ── 3. Training dari tmp_dir ──────────────────────────────────────────
        train_ds = tf.keras.utils.image_dataset_from_directory(
            tmp_dir,
            validation_split=0.2, subset="training",
            seed=SEED, image_size=IMG_SIZE,
            batch_size=BATCH_SIZE, label_mode="categorical",
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            tmp_dir,
            validation_split=0.2, subset="validation",
            seed=SEED, image_size=IMG_SIZE,
            batch_size=BATCH_SIZE, label_mode="categorical",
        )

        new_class_names = train_ds.class_names
        num_classes     = len(new_class_names)

        def preprocess_ds(images, labels):
            return preprocess_input(images), labels

        AUTOTUNE = tf.data.AUTOTUNE
        train_ds = train_ds.map(preprocess_ds).cache().shuffle(100).prefetch(AUTOTUNE)
        val_ds   = val_ds.map(preprocess_ds).cache().prefetch(AUTOTUNE)

        # Bangun model
        training_status["message"] = "Membangun model..."
        base_model = MobileNetV2(
            input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
        )
        base_model.trainable = False

        augmentation = tf.keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ], name="augmentation")

        inputs  = tf.keras.Input(shape=(*IMG_SIZE, 3))
        x       = augmentation(inputs)
        x       = base_model(x, training=False)
        x       = layers.GlobalAveragePooling2D()(x)
        x       = layers.Dropout(0.3)(x)
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        new_model = tf.keras.Model(inputs, outputs)

        new_model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        # Fase 1
        training_status["message"] = f"Training fase 1 ({epochs_phase1} epoch)..."
        h1   = new_model.fit(train_ds, validation_data=val_ds, epochs=epochs_phase1, verbose=0)
        acc1 = h1.history["val_accuracy"][-1] * 100

        # Fase 2 — fine-tuning
        training_status["message"] = f"Fine-tuning fase 2 ({epochs_phase2} epoch)..."
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        new_model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        h2   = new_model.fit(train_ds, validation_data=val_ds, epochs=epochs_phase2, verbose=0)
        acc2 = h2.history["val_accuracy"][-1] * 100

        # Simpan model
        training_status["message"] = "Menyimpan model..."
        new_model.save(str(MODEL_PATH))
        LABELS_PATH.write_text(json.dumps(new_class_names, ensure_ascii=False, indent=2))

        # Reload model aktif
        model       = new_model
        class_names = new_class_names

        result = {
            "status":           "selesai",
            "classes":          new_class_names,
            "total_images":     total,
            "val_acc_phase1":   round(acc1, 2),
            "val_acc_phase2":   round(acc2, 2),
        }
        training_status["last_result"] = result
        training_status["message"]     = "Training selesai."

    except Exception as e:
        training_status["message"]     = f"Error: {e}"
        training_status["last_result"] = {"status": "error", "detail": str(e)}
    finally:
        training_status["running"] = False
        # ── 4. Hapus folder temporary ─────────────────────────────────────────
        if tmp_dir and Path(tmp_dir).exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
            print(f"Temp dir dihapus: {tmp_dir}")


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/", summary="Status service")
def root():
    return {
        "status":      "ok",
        "model_ready": model is not None,
        "classes":     class_names,
        "training":    training_status,
    }


@app.post("/detect", summary="Deteksi gambar dari URL")
def detect(body: DetectRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model belum tersedia. Jalankan /train terlebih dahulu.")
    img     = download_image(str(body.url))
    results = run_prediction(img, body.top_k)
    return {
        "url":         str(body.url),
        "prediksi":    results,
        "label_utama": results[0]["label"],
        "confidence":  f"{results[0]['confidence']}%",
    }


@app.post("/train", summary="Latih model dari dataset di MinIO")
def train(body: TrainRequest):
    if not training_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Training sedang berjalan.")

    def run():
        try:
            do_training(body.epochs_phase1, body.epochs_phase2)
        finally:
            training_lock.release()

    t = threading.Thread(target=run, daemon=True)
    t.start()

    return {
        "status":  "started",
        "message": "Training dimulai. Gambar akan didownload dari MinIO ke folder temporary, lalu dihapus setelah selesai.",
        "epochs":  {"phase1": body.epochs_phase1, "phase2": body.epochs_phase2},
    }


@app.get("/train/status", summary="Status training")
def train_status():
    return training_status


@app.post("/model/reload", summary="Reload model dari disk")
def reload_model():
    global model, class_names
    try:
        load_model_from_disk()
        return {"status": "ok", "classes": class_names}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

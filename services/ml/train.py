"""
train.py — Training model image classification dengan MobileNetV2.

Cara pakai:
    uv run python train.py

Struktur dataset yang dibutuhkan:
    dataset/
    ├── kelas_a/   (min. 10 foto)
    ├── kelas_b/
    └── kelas_c/

Output:
    model_custom.keras   — model hasil training
    class_names.json     — daftar nama kelas
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from pathlib import Path

# ── Konfigurasi ──────────────────────────────────────────────────────────────
DATASET_DIR  = "dataset"
MODEL_PATH   = "model_custom.keras"
LABELS_PATH  = "class_names.json"
IMG_SIZE     = (224, 224)
BATCH_SIZE   = 8
SEED         = 42
EPOCHS_P1    = 10   # fase 1: latih head baru
EPOCHS_P2    = 10   # fase 2: fine-tuning


def load_datasets():
    print("\n[1/4] Memuat dataset...")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )

    class_names = train_ds.class_names
    print(f"  Kelas  : {class_names}")
    print(f"  Jumlah : {len(class_names)} kelas")

    def preprocess_ds(images, labels):
        return preprocess_input(images), labels

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.map(preprocess_ds).cache().shuffle(100).prefetch(AUTOTUNE)
    val_ds   = val_ds.map(preprocess_ds).cache().prefetch(AUTOTUNE)

    return train_ds, val_ds, class_names


def build_model(num_classes: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    print("\n[2/4] Membangun model...")

    base_model = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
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

    model = tf.keras.Model(inputs, outputs, name="mobilenetv2_custom")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    total_params     = model.count_params()
    trainable_params = sum(
        np.prod(v.shape) for v in model.trainable_variables
    )
    print(f"  Total parameter    : {total_params:,}")
    print(f"  Parameter dilatih  : {trainable_params:,}")

    return model, base_model


def train_phase1(model, train_ds, val_ds) -> tf.keras.callbacks.History:
    print(f"\n[3/4] Fase 1 — Training head ({EPOCHS_P1} epoch)...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_P1,
        verbose=1,
    )
    acc = history.history["val_accuracy"][-1] * 100
    print(f"  Val accuracy akhir : {acc:.1f}%")
    return history


def train_phase2(model, base_model, train_ds, val_ds) -> tf.keras.callbacks.History:
    print(f"\n[4/4] Fase 2 — Fine-tuning ({EPOCHS_P2} epoch)...")

    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_P2,
        verbose=1,
    )
    acc = history.history["val_accuracy"][-1] * 100
    print(f"  Val accuracy akhir : {acc:.1f}%")
    return history


def plot_history(h1, h2):
    epochs1 = range(1, len(h1.history["accuracy"]) + 1)
    epochs2 = range(len(epochs1) + 1, len(epochs1) + len(h2.history["accuracy"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

    ax1.plot(epochs1, h1.history["accuracy"],     "b-",  label="Train fase 1")
    ax1.plot(epochs1, h1.history["val_accuracy"], "b--", label="Val fase 1")
    ax1.plot(epochs2, h2.history["accuracy"],     "r-",  label="Train fase 2")
    ax1.plot(epochs2, h2.history["val_accuracy"], "r--", label="Val fase 2")
    ax1.set_title("Akurasi")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(epochs1, h1.history["loss"],     "b-",  label="Train fase 1")
    ax2.plot(epochs1, h1.history["val_loss"], "b--", label="Val fase 1")
    ax2.plot(epochs2, h2.history["loss"],     "r-",  label="Train fase 2")
    ax2.plot(epochs2, h2.history["val_loss"], "r--", label="Val fase 2")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.suptitle("Training History", fontsize=13)
    plt.tight_layout()
    plt.savefig("training_history.png", dpi=100)
    print("  Grafik disimpan : training_history.png")
    plt.show()


def save_model(model, class_names):
    model.save(MODEL_PATH)
    Path(LABELS_PATH).write_text(json.dumps(class_names, ensure_ascii=False, indent=2))
    print(f"\n  Model disimpan  : {MODEL_PATH}")
    print(f"  Label disimpan  : {LABELS_PATH}")
    print(f"  Kelas           : {class_names}")


def main():
    # Validasi dataset ada
    dataset_path = Path(DATASET_DIR)
    if not dataset_path.exists():
        print(f"ERROR: Folder '{DATASET_DIR}' tidak ditemukan.")
        print("Buat folder dataset dengan struktur:")
        print("  dataset/")
        print("  ├── kelas_a/")
        print("  └── kelas_b/")
        return

    kelas_list = [d for d in dataset_path.iterdir() if d.is_dir()]
    if len(kelas_list) < 2:
        print("ERROR: Dataset harus memiliki minimal 2 kelas (subfolder).")
        return

    print("=" * 50)
    print("  IMAGE CLASSIFICATION — TRAINING")
    print("=" * 50)
    print(f"  Dataset : {DATASET_DIR}/")
    for k in sorted(kelas_list):
        n = len(list(k.glob("*.jpg")) + list(k.glob("*.png")))
        print(f"    {k.name}: {n} foto")

    train_ds, val_ds, class_names = load_datasets()
    model, base_model             = build_model(len(class_names))
    h1                            = train_phase1(model, train_ds, val_ds)
    h2                            = train_phase2(model, base_model, train_ds, val_ds)

    print("\nMenyimpan model...")
    save_model(model, class_names)
    plot_history(h1, h2)

    print("\n✓ Training selesai. Jalankan API dengan:")
    print("  uv run uvicorn main:app --reload")


if __name__ == "__main__":
    main()

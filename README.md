# Recognition — Image Classification System

Sistem klasifikasi gambar berbasis **Transfer Learning MobileNetV2** dengan arsitektur microservice. Model dilatih dari dataset milik sendiri dan dapat digunakan untuk mendeteksi berbagai kategori gambar seperti produk, nominal uang, jenis tanaman, dan lainnya.

---

## Arsitektur

```
Client
  │
  ▼
Go API (port 8080)          ← REST API utama, PostgreSQL, MinIO
  │
  │  HTTP POST /detect
  ▼
Python FastAPI (port 8000)  ← ML inference & training
  │
  ▼
PostgreSQL (port 5432)      ← metadata deteksi & dataset
MinIO (port 9000)           ← penyimpanan gambar
```

---

## Tech Stack

| Komponen | Teknologi |
|----------|-----------|
| REST API | Go + Gin |
| ML Service | Python + FastAPI + TensorFlow 2.21 |
| Model | MobileNetV2 (Transfer Learning) |
| Database | PostgreSQL 16 |
| Object Storage | MinIO |
| Container | Docker + Docker Compose |

---

## Struktur Project

```
recognition/
├── services/
│   ├── api/                    ← Go REST API
│   │   ├── main.go
│   │   ├── go.mod
│   │   ├── Dockerfile
│   │   ├── handler/
│   │   │   ├── detect.go       ← endpoint deteksi & riwayat
│   │   │   ├── dataset.go      ← endpoint manajemen dataset
│   │   │   ├── train.go        ← endpoint training & reload model
│   │   │   └── health.go       ← health check
│   │   ├── storage/
│   │   │   ├── postgres.go     ← koneksi & migrasi PostgreSQL
│   │   │   └── minio.go        ← koneksi & operasi MinIO
│   │   └── model/
│   │       └── detection.go    ← struct data
│   └── ml/                     ← Python ML Service
│       ├── main.py             ← FastAPI inference & training
│       ├── train.py            ← script training standalone
│       ├── requirements.txt
│       └── Dockerfile
├── notebook.ipynb              ← eksplorasi & training interaktif
├── scripts/
│   └── upload_dataset.py       ← helper upload dataset batch
├── docker-compose.yml
├── model_custom.keras          ← model hasil training (auto-generated)
├── class_names.json            ← daftar kelas (auto-generated)
└── dataset/                    ← folder dataset lokal (untuk notebook)
    ├── kelas_a/
    └── kelas_b/
```

---

## Cara Menjalankan

### Prasyarat
- Docker & Docker Compose
- Python + uv (untuk training via notebook/script)

### 1. Training model (wajib sebelum menjalankan API)

**Via notebook (interaktif):**
```bash
uv run jupyter notebook notebook.ipynb
# Jalankan semua cell dari atas
```

**Via script (terminal):**
```bash
uv run python train.py
```

Hasil training: `model_custom.keras` dan `class_names.json` di root folder.

### 2. Jalankan semua service

```bash
docker compose up --build
```

### 3. Cek status

```bash
curl http://localhost:8080/health
```

---

## API Endpoints

### Go API — `http://localhost:8080`

#### Health
| Method | Endpoint | Deskripsi |
|--------|----------|-----------|
| `GET` | `/health` | Status semua service |

#### Deteksi Gambar
| Method | Endpoint | Deskripsi |
|--------|----------|-----------|
| `POST` | `/detect/url` | Deteksi gambar dari URL |
| `GET` | `/detections` | Riwayat semua deteksi |
| `GET` | `/detections/:id` | Detail satu deteksi |
| `DELETE` | `/detections/:id` | Hapus deteksi |

**Contoh deteksi:**
```bash
curl -X POST http://localhost:8080/detect/url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/gambar.jpg", "top_k": 3}'
```

**Response:**
```json
{
  "id": "uuid",
  "image_url": "https://...",
  "storage_url": "http://minio:9000/detections/...",
  "label": "nama_kelas",
  "confidence": "87.91%",
  "predictions": [
    {"rank": 1, "label": "nama_kelas", "confidence": 87.91},
    {"rank": 2, "label": "kelas_lain", "confidence": 8.23}
  ],
  "created_at": "2026-01-01T00:00:00Z"
}
```

#### Manajemen Dataset
| Method | Endpoint | Deskripsi |
|--------|----------|-----------|
| `POST` | `/dataset/upload` | Upload gambar training dari URL |
| `GET` | `/dataset` | List semua kelas & jumlah gambar |
| `GET` | `/dataset/:label` | List gambar dalam satu kelas |
| `DELETE` | `/dataset/:label/:filename` | Hapus satu gambar dari dataset |

**Contoh upload gambar training:**
```bash
curl -X POST http://localhost:8080/dataset/upload \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/gambar.jpg", "label": "nama_kelas"}'
```

#### Training
| Method | Endpoint | Deskripsi |
|--------|----------|-----------|
| `POST` | `/train` | Mulai training dari dataset di MinIO |
| `POST` | `/model/reload` | Reload model terbaru |

**Contoh trigger training:**
```bash
curl -X POST http://localhost:8080/train \
  -H "Content-Type: application/json" \
  -d '{"epochs_phase1": 10, "epochs_phase2": 10}'
```

**Pantau progress:**
```bash
curl http://localhost:8000/train/status
```

---

### ML Service — `http://localhost:8000`

| Method | Endpoint | Deskripsi |
|--------|----------|-----------|
| `GET` | `/` | Status service & model |
| `POST` | `/detect` | Deteksi langsung ke ML service |
| `POST` | `/train` | Trigger training |
| `GET` | `/train/status` | Status training berjalan |
| `POST` | `/model/reload` | Reload model dari disk |

---

## Alur Training via API

```
1. Upload gambar per kelas
   POST /dataset/upload  {"url": "...", "label": "kelas_a"}
   POST /dataset/upload  {"url": "...", "label": "kelas_b"}
   (minimal 5 gambar per kelas, minimal 2 kelas)

2. Cek dataset
   GET /dataset

3. Trigger training
   POST /train  {"epochs_phase1": 10, "epochs_phase2": 10}

4. Pantau progress
   GET http://localhost:8000/train/status

5. Setelah selesai, deteksi gambar baru
   POST /detect/url  {"url": "..."}
```

**Catatan:** Saat training, gambar didownload dari MinIO ke folder temporary, dilatih, lalu folder temporary dihapus otomatis. Gambar permanen hanya tersimpan di MinIO.

---

## Upload Dataset Batch

Gunakan script helper untuk upload banyak gambar sekaligus:

```bash
# Upload 10 gambar per kelas (default)
python scripts/upload_dataset.py

# Upload 20 gambar per kelas
python scripts/upload_dataset.py --count 20
```

Edit `scripts/upload_dataset.py` untuk mengubah kelas dan sumber gambar.

---

## Notebook Interaktif

`notebook.ipynb` berisi alur lengkap untuk eksplorasi dan training:

| Cell | Fungsi |
|------|--------|
| Import | Load library + tampilkan isi dataset |
| 1 | Load & split dataset 80/20, preview gambar |
| 2 | Bangun model MobileNetV2 + head baru |
| 3 | Training fase 1 — hanya head (10 epoch) |
| 4 | Fine-tuning fase 2 — buka 30 layer terakhir (10 epoch) |
| 5 | Simpan model ke `model_custom.keras` |
| 6 | Load model + fungsi `predict_custom()` |
| 7 | Prediksi dari URL |
| 8 | Prediksi dari file lokal |
| 9 | Evaluasi semua gambar dataset + akurasi total |

**Jalankan notebook:**
```bash
uv run jupyter notebook notebook.ipynb
```

---

## Struktur Dataset

```
dataset/
├── nama_kelas_1/
│   ├── foto1.jpg
│   ├── foto2.jpg
│   └── ...
└── nama_kelas_2/
    ├── foto1.jpg
    └── ...
```

**Ketentuan:**
- Minimal **2 kelas** (subfolder)
- Minimal **5 gambar per kelas** (disarankan 20–50+)
- Format: `.jpg` atau `.png`
- Nama folder = nama label kelas

---

## Cocok Digunakan Untuk

- Klasifikasi produk dari foto
- Deteksi nominal uang kertas
- Inspeksi kualitas produk (cacat / tidak cacat)
- Klasifikasi jenis dokumen
- Deteksi penyakit tanaman dari foto daun
- Sortir gambar berdasarkan kategori

**Tidak cocok untuk:**
- Presensi wajah (gunakan face_recognition / DeepFace)
- Deteksi objek + lokasi (gunakan YOLO)
- OCR / baca teks (gunakan Tesseract)

---

## Akses Service

| Service | URL | Kredensial |
|---------|-----|------------|
| Go API | http://localhost:8080 | — |
| ML Service | http://localhost:8000 | — |
| MinIO Console | http://localhost:9001 | `minioadmin` / `minioadmin` |
| PostgreSQL | localhost:5432 | `recognition` / `recognition` |

---

## Peringatan

- `docker compose down` — **aman**, data tetap ada
- `docker compose down -v` — **berbahaya**, menghapus volume PostgreSQL
- Gambar dataset tersimpan permanen di MinIO, tidak di disk lokal
- `model_custom.keras` dan `class_names.json` tersimpan di disk lokal (bind mount)

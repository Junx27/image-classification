"""
Script untuk upload gambar training ke API secara batch.
URL gambar diambil otomatis dari dog.ceo API.

Cara pakai:
    python scripts/upload_dataset.py

Atau custom kelas dan jumlah:
    python scripts/upload_dataset.py --count 20
"""

import argparse
import requests
import time

API_URL = "http://localhost:8080"

# Konfigurasi kelas yang ingin diupload
# Format: { "nama_label": "breed/path di dog.ceo" }
CLASSES = {
    "golden_retriever": "retriever/golden",
    "poodle":           "poodle/toy",
    "basset_hound":     "hound/basset",
}


def get_image_urls(breed: str, count: int) -> list[str]:
    """Ambil URL gambar dari dog.ceo API."""
    url = f"https://dog.ceo/api/breed/{breed}/images/random/{count}"
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    return r.json()["message"]


def upload_image(image_url: str, label: str) -> dict:
    """Upload satu gambar ke API."""
    r = requests.post(
        f"{API_URL}/dataset/upload",
        json={"url": image_url, "label": label},
        timeout=30,
    )
    return r.json()


def main():
    parser = argparse.ArgumentParser(description="Upload dataset gambar ke API")
    parser.add_argument("--count", type=int, default=10, help="Jumlah gambar per kelas (default: 10)")
    parser.add_argument("--api",   type=str, default=API_URL, help="URL API (default: http://localhost:8080)")
    args = parser.parse_args()

    global API_URL
    API_URL = args.api

    print(f"Upload {args.count} gambar per kelas ke {API_URL}")
    print("=" * 50)

    for label, breed in CLASSES.items():
        print(f"\n[{label}] Mengambil {args.count} URL dari dog.ceo...")
        try:
            urls = get_image_urls(breed, args.count)
        except Exception as e:
            print(f"  ERROR ambil URL: {e}")
            continue

        ok = 0
        for i, url in enumerate(urls, 1):
            try:
                result = upload_image(url, label)
                if "error" in result:
                    print(f"  [{i}/{len(urls)}] SKIP — {result['error']}")
                else:
                    ok += 1
                    print(f"  [{i}/{len(urls)}] OK — total kelas: {result.get('total_in_class', '?')}")
            except Exception as e:
                print(f"  [{i}/{len(urls)}] ERROR — {e}")
            time.sleep(0.2)  # jangan terlalu cepat

        print(f"  Selesai: {ok}/{len(urls)} gambar berhasil diupload")

    # Tampilkan ringkasan dataset
    print("\n" + "=" * 50)
    print("Ringkasan dataset:")
    try:
        r = requests.get(f"{API_URL}/dataset", timeout=10)
        data = r.json()
        for cls in data.get("classes", []):
            print(f"  {cls['label']:<25} {cls['count']} gambar")
        print(f"\n  Total: {data.get('total_images', 0)} gambar, {data.get('total_classes', 0)} kelas")
    except Exception as e:
        print(f"  Gagal ambil ringkasan: {e}")

    print("\nUntuk mulai training:")
    print(f"  curl -X POST {API_URL}/train -H 'Content-Type: application/json' -d '{{\"epochs_phase1\": 10, \"epochs_phase2\": 10}}'")


if __name__ == "__main__":
    main()

"""
Phase 1.0: Download and extract COVID-QU-Ex (anasmohammedtahir/covidqu) from Kaggle public API
into D:/ClinFusionAI/datasets/covid_qu_ex/.
"""

import os
import zipfile
import urllib.request

BASE_DIR = r"D:\ClinFusionAI"
DEST_DIR = os.path.join(BASE_DIR, "datasets", "covid_qu_ex")
ZIP_PATH = os.path.join(DEST_DIR, "covidqu.zip")
URL = "https://www.kaggle.com/api/v1/datasets/download/anasmohammedtahir/covidqu"

os.makedirs(DEST_DIR, exist_ok=True)


def main():
    if not os.path.exists(ZIP_PATH) or os.path.getsize(ZIP_PATH) < 1_000_000_000:
        print(f"Downloading COVID-QU-Ex from {URL} to {ZIP_PATH}...")
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(ZIP_PATH, "wb") as out:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 4 * 1024 * 1024
            next_report = 100 * 1024 * 1024
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    pct = 100.0 * downloaded / total if total else 0.0
                    print(f"  Downloaded {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%)")
                    next_report += 100 * 1024 * 1024
        print(f"Download complete: {os.path.getsize(ZIP_PATH) / 1e6:.1f} MB")
    else:
        print(f"Zip already exists: {ZIP_PATH} ({os.path.getsize(ZIP_PATH) / 1e6:.1f} MB)")

    print(f"Extracting {ZIP_PATH} into {DEST_DIR}...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(DEST_DIR)
    print("Extraction complete!")


if __name__ == "__main__":
    main()

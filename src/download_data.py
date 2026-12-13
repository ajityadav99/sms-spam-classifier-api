"""Download the UCI SMS Spam Collection and verify its checksum.

Run:  python -m src.download_data
"""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"
ZIP_PATH = RAW / "smsspamcollection.zip"
DATA_PATH = RAW / "SMSSpamCollection"


def main() -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, ZIP_PATH)
    digest = hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest()
    if digest != SHA256:
        ZIP_PATH.unlink()
        raise RuntimeError(f"Checksum mismatch ({digest}); file removed.")
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extract("SMSSpamCollection", RAW)
    print(f"Data ready at {DATA_PATH.relative_to(ROOT)}")
    return DATA_PATH


if __name__ == "__main__":
    main()

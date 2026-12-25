#!/usr/bin/env python3
"""
Fetch the pre-trained face models used by the screening backend.

Both files come from the official OpenCV Zoo. They are intentionally NOT
committed to the repository (the SFace weights alone are ~37 MB), so run this
once after cloning, and let the Docker build run it too.

    python download_models.py

The backend degrades gracefully if the models are missing - it falls back to
Haar detection plus correlation matching and reports that in /health - but
1:1 identity verification is only trustworthy with these weights present.
"""

import hashlib
import os
import sys
import urllib.request

BASE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models"

MODELS = {
    "face_detection_yunet_2023mar.onnx": {
        "url": f"{BASE_URL}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "min_bytes": 150_000,
        "purpose": "YuNet - face detection with 5-point landmarks",
    },
    "face_recognition_sface_2021dec.onnx": {
        "url": f"{BASE_URL}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "min_bytes": 30_000_000,
        "purpose": "SFace - 128-d face embeddings for 1:1 verification",
    },
}

MODEL_DIR = os.getenv(
    "MODEL_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_models"),
)


def download(name, spec):
    destination = os.path.join(MODEL_DIR, name)

    if os.path.exists(destination) and os.path.getsize(destination) >= spec["min_bytes"]:
        print(f"  [skip] {name} already present "
              f"({os.path.getsize(destination) / 1_048_576:.1f} MB)")
        return True

    print(f"  [get ] {name}  -  {spec['purpose']}")
    temp_path = destination + ".part"
    try:
        with urllib.request.urlopen(spec["url"], timeout=120) as response, \
                open(temp_path, "wb") as handle:
            while True:
                chunk = response.read(262_144)
                if not chunk:
                    break
                handle.write(chunk)
    except Exception as exc:
        print(f"  [FAIL] {name}: {exc}", file=sys.stderr)
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return False

    size = os.path.getsize(temp_path)
    if size < spec["min_bytes"]:
        print(f"  [FAIL] {name}: only {size} bytes, expected at least "
              f"{spec['min_bytes']} - refusing a truncated model", file=sys.stderr)
        os.remove(temp_path)
        return False

    os.replace(temp_path, destination)
    digest = hashlib.sha256(open(destination, "rb").read()).hexdigest()
    print(f"  [ ok ] {name}  {size / 1_048_576:.1f} MB  sha256={digest[:16]}...")
    return True


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Model directory: {MODEL_DIR}")

    results = {name: download(name, spec) for name, spec in MODELS.items()}

    if not all(results.values()):
        failed = ", ".join(n for n, ok in results.items() if not ok)
        print(f"\nFailed to fetch: {failed}", file=sys.stderr)
        return 1

    print("\nAll face models are in place.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

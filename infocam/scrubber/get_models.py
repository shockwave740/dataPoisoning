"""
get_models.py - one-time download of the ADVERSARY models used by measure.py.

The Scrubber itself (Tier 0) needs no download: the Haar cascades ship inside
opencv-python. Only the measurement harness (and the optional --detector dnn)
needs these two files.

    python get_models.py                  # download from GitHub (needs internet once)
    python get_models.py path/to/buffalo_s.zip   # offline: use a zip you carried over on USB

After this, everything runs with wifi off.
"""

import os
import sys
import urllib.request
import zipfile

URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
WANT = ["det_500m.onnx", "w600k_mbf.onnx"]


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    if all(os.path.exists(os.path.join(MODEL_DIR, f)) for f in WANT):
        print("Models already present in", MODEL_DIR)
        return
    if len(sys.argv) > 1:
        zpath = sys.argv[1]
    else:
        zpath = os.path.join(MODEL_DIR, "buffalo_s.zip")
        print("Downloading", URL, "(~120 MB, one time)...")

        def hook(n, bs, total):
            if total > 0:
                sys.stdout.write(f"\r  {min(100, n * bs * 100 // total):3d}%")
                sys.stdout.flush()
        urllib.request.urlretrieve(URL, zpath, hook)
        print()
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            base = os.path.basename(name)
            if base in WANT:
                with z.open(name) as src, open(os.path.join(MODEL_DIR, base), "wb") as dst:
                    dst.write(src.read())
                print("  extracted", base)
    if len(sys.argv) == 1:
        os.remove(zpath)
    missing = [f for f in WANT if not os.path.exists(os.path.join(MODEL_DIR, f))]
    if missing:
        sys.exit(f"Missing after extract: {missing}")
    print("Done. Models in", MODEL_DIR)


if __name__ == "__main__":
    main()
